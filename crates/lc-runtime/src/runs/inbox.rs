//! Authorized task discovery for run clients.
use super::{request_principal, run_error_response, RunError, RunService};
use crate::progress::{TaskPhase, TaskProgress};
use axum::{
    extract::{Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use lc_core::Principal;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// A stable position in the creation-ordered run inbox.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct InboxCursor {
    /// Creation time from the journal.
    pub started_at_ms: u64,
    /// Tie breaker for runs created in the same millisecond.
    pub run_id: String,
}

/// Selects the tasks visible in the inbox.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InboxFilter {
    /// All authorized runs.
    #[default]
    All,
    /// Runs waiting for input, an approval or verification.
    Pending,
    /// Queued and executing runs.
    Active,
    /// Successful, failed or cancelled runs.
    Finished,
}

/// A run metadata row without prompts, replies or credentials.
#[derive(Clone, Debug, Serialize)]
pub struct InboxEntry {
    /// Creation cursor and run identity.
    #[serde(flatten)]
    pub cursor: InboxCursor,
    /// Current task phase.
    pub phase: TaskPhase,
    /// Latest event timestamp.
    pub updated_at_ms: u64,
    /// Pending approval needs review.
    pub approval_required: bool,
    /// Pending question needs a reply.
    pub answer_required: bool,
    /// External operations need verification.
    pub verification_required: bool,
}

/// One page of authorized inbox rows.
#[derive(Clone, Debug, Serialize)]
pub struct InboxPage {
    /// Page rows ordered by creation.
    pub entries: Vec<InboxEntry>,
    /// Continue at this cursor when there are unscanned candidates or more matches.
    pub next_cursor: Option<InboxCursor>,
}

impl RunService {
    async fn inbox_state(
        &self,
        id: &str,
        principal: Option<&Principal>,
    ) -> Result<Option<(TaskProgress, bool, bool)>, RunError> {
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            let (progress, view) = self.read_control_snapshot(id, principal, true).await?;
            return Ok(Some((
                progress,
                view.awaiting_answer,
                // An operation reserved by a running or queued worker is not
                // actionable by an operator until the worker stops.
                view.recovery_action() == crate::managed::RecoveryAction::VerifyOperations,
            )));
        }
        Ok(self
            .progress_as(id, principal)
            .await?
            .map(|progress| (progress, false, false)))
    }

    async fn inbox_candidates(
        &self,
        principal: Option<&Principal>,
        after: Option<&InboxCursor>,
    ) -> Result<(Vec<(InboxCursor, u64)>, bool), RunError> {
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            const WINDOW: usize = 128;
            let mut rows = self
                .managed_inbox_candidates(principal, after, WINDOW + 1)
                .await?;
            let more = rows.len() > WINDOW;
            rows.truncate(WINDOW);
            return Ok((rows, more));
        }
        let _ = principal;
        let mut runs = self
            .journal()
            .list_runs()
            .await
            .map_err(|err| RunError::Journal(err.to_string()))?;
        runs.sort_unstable_by(|a, b| {
            (a.started_at_ms, &a.run_id).cmp(&(b.started_at_ms, &b.run_id))
        });
        let rows = runs
            .into_iter()
            .map(|run| {
                (
                    InboxCursor {
                        started_at_ms: run.started_at_ms,
                        run_id: run.run_id,
                    },
                    run.updated_at_ms,
                )
            })
            .filter(|(cursor, _)| after.is_none_or(|after| cursor > after))
            .collect();
        Ok((rows, false))
    }

    /// Lists authorized tasks by creation time and run ID.
    ///
    /// Status filters use current state, so a task can change categories between
    /// page requests. Use the ID-specific progress endpoint to follow a task.
    pub async fn inbox_as(
        &self,
        principal: Option<&Principal>,
        filter: InboxFilter,
        after: Option<&InboxCursor>,
        limit: usize,
    ) -> Result<InboxPage, RunError> {
        if self.is_multi_tenant() && principal.is_none() {
            return Err(RunError::Forbidden("authentication required".into()));
        }
        let limit = limit.clamp(1, 100);
        let (candidates, more) = self.inbox_candidates(principal, after).await?;
        let mut last_checked = None;
        let mut entries = Vec::<InboxEntry>::with_capacity(limit);
        for (cursor, updated_at_ms) in candidates {
            let (progress, needs_answer, needs_reconciliation) =
                match self.inbox_state(&cursor.run_id, principal).await {
                    Ok(Some(state)) => state,
                    Ok(None) | Err(RunError::Forbidden(_) | RunError::NotFound(_)) => continue,
                    Err(err) => return Err(err),
                };
            let terminal = matches!(
                progress.phase,
                TaskPhase::Succeeded | TaskPhase::Failed | TaskPhase::Cancelled
            );
            let approval_required = !terminal && progress.pending_approval.is_some();
            let answer_required = !terminal && (progress.open_question.is_some() || needs_answer);
            let verification_required = needs_reconciliation
                || (progress.phase == TaskPhase::Paused
                    && !progress.recovery.affected_steps.is_empty());
            let include = match filter {
                InboxFilter::All => true,
                InboxFilter::Pending => {
                    approval_required || answer_required || verification_required
                }
                InboxFilter::Active => {
                    matches!(progress.phase, TaskPhase::Queued | TaskPhase::Running)
                }
                InboxFilter::Finished => terminal,
            };
            if include && entries.len() == limit {
                let next_cursor = entries.last().map(|entry| entry.cursor.clone());
                return Ok(InboxPage {
                    entries,
                    next_cursor,
                });
            }
            last_checked = Some(cursor.clone());
            if !include {
                continue;
            }
            entries.push(InboxEntry {
                cursor,
                phase: progress.phase,
                updated_at_ms,
                approval_required,
                answer_required,
                verification_required,
            });
        }
        Ok(InboxPage {
            entries,
            next_cursor: if more { last_checked } else { None },
        })
    }
}

#[derive(Deserialize)]
pub(super) struct InboxQuery {
    #[serde(default)]
    filter: InboxFilter,
    after_started_at_ms: Option<u64>,
    after_run_id: Option<String>,
    limit: Option<usize>,
}

pub(super) async fn list(
    State(service): State<Arc<RunService>>,
    headers: HeaderMap,
    Query(query): Query<InboxQuery>,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    let after = match (query.after_started_at_ms, query.after_run_id) {
        (None, None) => None,
        (Some(started_at_ms), Some(run_id)) if !run_id.is_empty() => Some(InboxCursor {
            started_at_ms,
            run_id,
        }),
        _ => return (StatusCode::BAD_REQUEST, "incomplete inbox cursor").into_response(),
    };
    match service
        .inbox_as(
            principal.as_ref(),
            query.filter,
            after.as_ref(),
            query.limit.unwrap_or(20),
        )
        .await
    {
        Ok(page) => Json(page).into_response(),
        Err(err) => run_error_response(err),
    }
}
