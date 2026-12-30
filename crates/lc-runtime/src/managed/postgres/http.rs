//! Authenticated HTTP entry point for the native PostgreSQL service.
use super::{Phase, PostgresError, PostgresService};
use crate::{
    identity::{IdentityConfig, IdentityResolution},
    managed::Command,
};
use axum::{
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event as Frame, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use lc_agents::durable::RunEventKind;
use lc_core::Principal;
use serde::Deserialize;
use serde_json::json;
use std::{convert::Infallible, time::Duration};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

#[path = "inbox.rs"]
mod inbox;

#[derive(Clone)]
struct Api {
    service: PostgresService,
    identity: IdentityConfig,
}

impl Api {
    fn principal(&self, headers: &HeaderMap) -> Result<Principal, StatusCode> {
        match self.identity.resolve(headers) {
            IdentityResolution::Authenticated(principal) => Ok(principal),
            _ => Err(StatusCode::UNAUTHORIZED),
        }
    }
}

/// Build a native PostgreSQL managed API. Every request requires a trusted
/// principal. Callers using trusted proxy headers must strip client-supplied
/// identity headers at the proxy.
pub fn router(service: PostgresService, identity: IdentityConfig) -> Router {
    Router::new()
        .route("/v1/runs", get(inbox::list).post(submit))
        .route("/v1/runs/{id}", get(view))
        .route("/v1/runs/{id}/control", get(control).post(command))
        .route("/v1/runs/{id}/events", get(events))
        .route("/v1/runs/{id}/events/stream", get(stream))
        .route("/v1/runs/{id}/report", get(report))
        .route("/v1/runs/{id}/cancel", post(cancel))
        .layer(DefaultBodyLimit::max(1024 * 1024))
        .with_state(Api { service, identity })
}

fn failure(err: PostgresError) -> Response {
    let (status, message) = match err {
        PostgresError::Input(message) => (StatusCode::BAD_REQUEST, message),
        PostgresError::Conflict(message) => (StatusCode::CONFLICT, message),
        PostgresError::NotFound => (StatusCode::NOT_FOUND, "run not found"),
        PostgresError::LostLease => (StatusCode::CONFLICT, "lease changed"),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "managed service unavailable",
        ),
    };
    (status, Json(json!({"error":message}))).into_response()
}

#[derive(Deserialize)]
struct Submission {
    input: String,
    run_id: Option<String>,
}

async fn submit(
    State(api): State<Api>,
    headers: HeaderMap,
    Json(body): Json<Submission>,
) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    let id = if let Some(id) = body.run_id {
        id
    } else {
        use std::fmt::Write as _;
        let mut random = [0_u8; 16];
        if getrandom::fill(&mut random).is_err() {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        let mut id = String::with_capacity(32);
        for byte in random {
            if write!(id, "{byte:02x}").is_err() {
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            }
        }
        id
    };
    match api.service.submit(&who, &id, &body.input).await {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id":id,"status":"queued"})),
        )
            .into_response(),
        Err(err) => failure(err),
    }
}

async fn view(State(api): State<Api>, Path(id): Path<String>, headers: HeaderMap) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    match api.service.view(&who, &id).await {
        Ok(state) => {
            let phase = match state.phase {
                Phase::Queued => "queued",
                Phase::Leased => "running",
                Phase::Waiting => "paused",
                Phase::Succeeded => "succeeded",
                Phase::Failed => "failed",
                Phase::Cancelled => "cancelled",
            };
            let output = if state.phase == Phase::Succeeded {
                state.outcome.as_deref()
            } else {
                None
            };
            Json(json!({"run_id":id,"phase":phase,"output":output,"state":state})).into_response()
        }
        Err(err) => failure(err),
    }
}

async fn control(State(api): State<Api>, Path(id): Path<String>, headers: HeaderMap) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    match api.service.view(&who, &id).await {
        Ok(state) => Json(
            json!({"version":state.revision, "applied":state.applied_revision,
                "generation":state.generation, "key":state.wait_key,
                "awaiting_answer":state.awaiting_answer, "verifying":state.verifying
            }),
        )
        .into_response(),
        Err(err) => failure(err),
    }
}

async fn command(
    State(api): State<Api>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<Command>,
) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    match api.service.command(&who, &id, body).await {
        Ok(receipt) => Json(receipt).into_response(),
        Err(err) => failure(err),
    }
}

async fn cancel(State(api): State<Api>, Path(id): Path<String>, headers: HeaderMap) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    match api.service.cancel_current(&who, &id).await {
        Ok(receipt) => Json(receipt).into_response(),
        Err(err) => failure(err),
    }
}

async fn report(State(api): State<Api>, Path(id): Path<String>, headers: HeaderMap) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    match api.service.completion_report(&who, &id).await {
        Ok(Some(report)) => Json(report).into_response(),
        Ok(None) => StatusCode::NOT_FOUND.into_response(),
        Err(err) => failure(err),
    }
}

#[derive(Deserialize)]
struct Cursor {
    after: Option<u64>,
    limit: Option<usize>,
}

async fn events(
    State(api): State<Api>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Query(query): Query<Cursor>,
) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    match api
        .service
        .events(&who, &id, query.after, query.limit.unwrap_or(100))
        .await
    {
        Ok(events) => Json(events).into_response(),
        Err(err) => failure(err),
    }
}

impl PostgresService {
    async fn journal_head(&self, who: &Principal, id: &str) -> Result<Option<u64>, PostgresError> {
        let store = &self.store;
        let next: i64 = sqlx::query_scalar(
            "SELECT next_seq FROM lc_managed_runs
            WHERE namespace=$1 AND family=$2 AND tenant=$3 AND actor=$4 AND run_id=$5",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&who.tenant_id)
        .bind(&who.subject)
        .bind(id)
        .fetch_optional(&store.pool)
        .await?
        .ok_or(PostgresError::NotFound)?;
        u64::try_from(next)
            .map(|n| n.checked_sub(1))
            .map_err(|_| PostgresError::Conflict("invalid journal head"))
    }
}

async fn stream(
    State(api): State<Api>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Query(query): Query<Cursor>,
) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    let header = headers
        .get("Last-Event-ID")
        .and_then(|value| value.to_str().ok());
    let mut after = match header {
        Some(value) => match value.parse::<u64>() {
            Ok(n) => Some(query.after.map_or(n, |asked| asked.max(n))),
            Err(_) => return StatusCode::BAD_REQUEST.into_response(),
        },
        None => query.after,
    };
    match api.service.journal_head(&who, &id).await {
        Ok(head) if after.is_some_and(|cursor| head.is_none_or(|last| cursor > last)) => {
            return failure(PostgresError::Conflict(
                "event cursor is ahead of journal head",
            ));
        }
        Ok(_) => {}
        Err(err) => return failure(err),
    }
    let (tx, rx) = mpsc::channel::<Result<Frame, Infallible>>(32);
    tokio::spawn(async move {
        let mut terminal_seen = false;
        loop {
            let rows = match api.service.events(&who, &id, after, 64).await {
                Ok(rows) => rows,
                Err(_) => {
                    let _ = tokio::time::timeout(
                        Duration::from_secs(5),
                        tx.send(Ok(Frame::default()
                            .event("error")
                            .data("journal unavailable"))),
                    )
                    .await;
                    return;
                }
            };
            if rows.is_empty() {
                if terminal_seen || tx.is_closed() {
                    return;
                }
                // Check phase after reading the journal and read it once more
                // when terminal state is observed. A completion may have
                // committed between the first two queries.
                terminal_seen = api.service.view(&who, &id).await.is_ok_and(|view| {
                    matches!(
                        view.phase,
                        Phase::Succeeded | Phase::Failed | Phase::Cancelled
                    )
                });
                if !terminal_seen {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                continue;
            }
            for row in rows {
                after = Some(row.seq);
                terminal_seen |= matches!(
                    row.event,
                    RunEventKind::RunFinished { .. }
                        | RunEventKind::RunFailed { .. }
                        | RunEventKind::RunCancelled { .. }
                );
                let Ok(frame) = Frame::default()
                    .event("run_event")
                    .id(row.seq.to_string())
                    .json_data(row)
                else {
                    return;
                };
                if !tokio::time::timeout(Duration::from_secs(5), tx.send(Ok(frame)))
                    .await
                    .is_ok_and(|r| r.is_ok())
                {
                    return;
                }
            }
        }
    });
    Sse::new(ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}
