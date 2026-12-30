//! Bounded owner-scoped listing for PostgreSQL managed runs.
use super::{failure, Api};
use crate::{
    managed::postgres::{Phase, PostgresError, PostgresService, State},
    progress::TaskPhase,
    runs::{InboxCursor, InboxEntry, InboxFilter, InboxPage},
};
use axum::{
    extract::{Query, State as AxumState},
    http::HeaderMap,
    response::{IntoResponse, Response},
    Json,
};
use lc_core::Principal;
use serde::Deserialize;
use sqlx::Row;

#[derive(Deserialize)]
pub(super) struct InboxQuery {
    #[serde(default)]
    filter: InboxFilter,
    after_started_at_ms: Option<u64>,
    after_run_id: Option<String>,
    limit: Option<usize>,
}

fn task_phase(phase: Phase) -> TaskPhase {
    match phase {
        Phase::Queued => TaskPhase::Queued,
        Phase::Leased => TaskPhase::Running,
        Phase::Waiting => TaskPhase::Paused,
        Phase::Succeeded => TaskPhase::Succeeded,
        Phase::Failed => TaskPhase::Failed,
        Phase::Cancelled => TaskPhase::Cancelled,
    }
}

impl PostgresService {
    async fn inbox_page(
        &self,
        who: &Principal,
        query: InboxQuery,
    ) -> Result<InboxPage, PostgresError> {
        const WINDOW: usize = 128;
        let (time, id) = match (query.after_started_at_ms, query.after_run_id) {
            (None, None) => (-1, String::new()),
            (Some(time), Some(id)) if !id.is_empty() && id.len() <= 96 => (
                i64::try_from(time).map_err(|_| PostgresError::Input("invalid inbox cursor"))?,
                id,
            ),
            _ => return Err(PostgresError::Input("incomplete inbox cursor")),
        };
        let limit = query.limit.unwrap_or(20).clamp(1, 100);
        let store = &self.store;
        let rows = sqlx::query("SELECT r.run_id, r.created_at, r.phase, r.state,
            floor(extract(epoch FROM statement_timestamp()) * 1000)::bigint AS observed,
            COALESCE((SELECT (e.data::jsonb->>'at_ms')::bigint FROM lc_managed_events e
              WHERE e.namespace=r.namespace AND e.family=r.family AND e.run_id=r.run_id
              ORDER BY e.seq DESC LIMIT 1), r.created_at) AS updated,
            EXISTS(SELECT 1 FROM lc_managed_operations op WHERE op.namespace=r.namespace
              AND op.family=r.family AND op.run_id=r.run_id AND op.receipt IS NULL) AS unconfirmed
            FROM lc_managed_runs r WHERE r.namespace=$1 AND r.family=$2 AND r.tenant=$3 AND r.actor=$4
            AND (r.created_at,r.run_id)>($5,$6) ORDER BY r.created_at,r.run_id LIMIT $7")
            .bind(&store.namespace).bind(&store.family).bind(&who.tenant_id).bind(&who.subject)
            .bind(time).bind(id).bind((WINDOW + 1) as i64).fetch_all(&store.pool).await?;
        let more = rows.len() > WINDOW;
        let mut entries = Vec::<InboxEntry>::new();
        let mut last_checked = None;
        for row in rows.into_iter().take(WINDOW) {
            let timestamp = |name| -> Result<u64, PostgresError> {
                u64::try_from(row.try_get::<i64, _>(name)?)
                    .map_err(|_| PostgresError::Conflict("invalid inbox timestamp"))
            };
            let cursor = InboxCursor {
                run_id: row.try_get("run_id")?,
                started_at_ms: timestamp("created_at")?,
            };
            let phase = Phase::parse(row.try_get::<&str, _>("phase")?)?;
            let state: State = serde_json::from_str(row.try_get::<&str, _>("state")?)?;
            let observed = timestamp("observed")?;
            let answer = !phase.terminal()
                && state.waiting
                && state.answer.is_none()
                && state.wait.as_ref().is_some_and(|w| {
                    w.source.is_none()
                        && w.due.is_none()
                        && w.deadline.is_none_or(|deadline| deadline > observed)
                });
            let verify = state.verifying
                || (!matches!(phase, Phase::Queued | Phase::Leased)
                    && row.try_get::<bool, _>("unconfirmed")?);
            let include = match query.filter {
                InboxFilter::All => true,
                InboxFilter::Pending => answer || verify,
                InboxFilter::Active => matches!(phase, Phase::Queued | Phase::Leased),
                InboxFilter::Finished => phase.terminal(),
            };
            if include && entries.len() == limit {
                return Ok(InboxPage {
                    next_cursor: entries.last().map(|row| row.cursor.clone()),
                    entries,
                });
            }
            last_checked = Some(cursor.clone());
            if include {
                entries.push(InboxEntry {
                    cursor,
                    phase: task_phase(phase),
                    updated_at_ms: timestamp("updated")?,
                    approval_required: false,
                    answer_required: answer,
                    verification_required: verify,
                });
            }
        }
        Ok(InboxPage {
            entries,
            next_cursor: if more { last_checked } else { None },
        })
    }
}

pub(super) async fn list(
    AxumState(api): AxumState<Api>,
    headers: HeaderMap,
    Query(query): Query<InboxQuery>,
) -> Response {
    let who = match api.principal(&headers) {
        Ok(who) => who,
        Err(status) => return status.into_response(),
    };
    match api.service.inbox_page(&who, query).await {
        Ok(page) => Json(page).into_response(),
        Err(err) => failure(err),
    }
}
