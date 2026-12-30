//! Metadata-only diagnostic exports for offline comparisons.
use super::{request_principal, run_error_response, RunError, RunService};
use crate::{evidence::EvidenceConclusion, progress::TaskPhase, trace::TraceEntryKind};
use axum::{
    extract::{Path, State},
    http::HeaderMap,
    response::{IntoResponse, Response},
    Json,
};
use lc_core::Principal;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// An event coordinate without tool arguments, output, or annotations.
#[derive(Debug, Serialize, Deserialize)]
pub struct DiagnosticEvent {
    /// Sequence reported by the source trace.
    pub source_seq: u64,
    /// Timestamp if known.
    pub at_ms: Option<u64>,
    /// Event category.
    pub kind: TraceEntryKind,
}

/// A portable, payload-free diagnostic record.
#[derive(Debug, Serialize, Deserialize)]
pub struct RunDiagnostics {
    /// Version of the export format.
    pub schema_version: u32,
    /// Authorized source run ID.
    pub run_id: String,
    /// Phase at the time of capture.
    pub phase: TaskPhase,
    /// Journal version used to build the trace.
    pub journal_version: u64,
    /// Persisted completion verdict if present.
    pub conclusion: Option<EvidenceConclusion>,
    /// Time and category of each recorded trace event.
    pub timeline: Vec<DiagnosticEvent>,
}

/// Measured difference between two traces already matched to the same case.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct DiagnosticComparison {
    /// Completion verdict from the baseline trace.
    pub baseline: Option<EvidenceConclusion>,
    /// Completion verdict from the candidate trace.
    pub candidate: Option<EvidenceConclusion>,
    /// Recorded tool starts in the baseline trace.
    pub baseline_tool_starts: usize,
    /// Recorded tool starts in the candidate trace.
    pub candidate_tool_starts: usize,
    /// Start-to-finish time from recorded timestamps, when both exist.
    pub baseline_elapsed_ms: Option<u64>,
    /// Start-to-finish time from recorded timestamps, when both exist.
    pub candidate_elapsed_ms: Option<u64>,
}

impl RunDiagnostics {
    /// Compares two captures of the same externally identified case.
    /// Incomplete timestamps remain unknown and no tool is executed.
    pub fn compare(&self, candidate: &Self) -> Result<DiagnosticComparison, &'static str> {
        if self.schema_version != 1 || candidate.schema_version != 1 {
            return Err("unsupported diagnostics schema");
        }
        fn elapsed(trace: &RunDiagnostics) -> Option<u64> {
            let start = trace
                .timeline
                .iter()
                .find(|e| e.kind == TraceEntryKind::RunStarted)?
                .at_ms?;
            let terminal = trace
                .timeline
                .iter()
                .rev()
                .find(|e| {
                    matches!(
                        e.kind,
                        TraceEntryKind::Finish | TraceEntryKind::Failure | TraceEntryKind::Cancel
                    )
                })?
                .at_ms?;
            terminal.checked_sub(start)
        }
        fn tool_starts(trace: &RunDiagnostics) -> usize {
            trace
                .timeline
                .iter()
                .filter(|e| e.kind == TraceEntryKind::ToolStarted)
                .count()
        }
        Ok(DiagnosticComparison {
            baseline: self.conclusion,
            candidate: candidate.conclusion,
            baseline_tool_starts: tool_starts(self),
            candidate_tool_starts: tool_starts(candidate),
            baseline_elapsed_ms: elapsed(self),
            candidate_elapsed_ms: elapsed(candidate),
        })
    }
}

impl RunService {
    /// Captures authorized trace coordinates as portable comparison input.
    ///
    /// Prompts, replies, tool arguments, secrets, arbitrary trace details and
    /// artifact references are omitted. The run ID still identifies the source.
    pub async fn export_diagnostics_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<Option<RunDiagnostics>, RunError> {
        Ok(self
            .trace_as(run_id, principal)
            .await?
            .map(|trace| RunDiagnostics {
                schema_version: 1,
                run_id: trace.run_id,
                phase: trace.phase,
                journal_version: trace.version,
                conclusion: trace.conclusion,
                timeline: trace
                    .entries
                    .into_iter()
                    .map(|entry| DiagnosticEvent {
                        source_seq: entry.seq,
                        at_ms: entry.at_ms,
                        kind: entry.kind,
                    })
                    .collect(),
            }))
    }
}

pub(super) async fn export(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(err) => return run_error_response(err),
    };
    match service
        .export_diagnostics_as(&run_id, principal.as_ref())
        .await
    {
        Ok(Some(diagnostics)) => Json(diagnostics).into_response(),
        Ok(None) => run_error_response(RunError::NotFound(run_id)),
        Err(err) => run_error_response(err),
    }
}
