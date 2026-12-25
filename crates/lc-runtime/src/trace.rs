//! Read-only trace view and action gateway (0.37.0 F13).
//!
//! A [`TraceView`] projects a run's journal events (plus optional approvals,
//! remote operations and evidence reports) into an ordered, redacted timeline.
//! The same view renders to JSON, deterministic text and escaped HTML, so an
//! interactive page and a text-only client present identical facts and submit
//! identical actions.
//!
//! Actions are validated by [`TraceActionLog`]: the caller must own the run,
//! the page's `expected_version` must match the current trace version (stale
//! pages are rejected), a duplicate `request_id` returns the original result
//! without triggering a new operation, and the resulting version/message is
//! independent of the submission channel (UI, text or API). The HTML view
//! contains no scripts, no inline event handlers and no credentials.

use std::collections::HashMap;

use lc_agents::durable::{RunEvent, RunEventKind, RunRequestStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::evidence::{EvidenceConclusion, EvidenceReport};
use crate::governance::{ApprovalSnapshot, ApprovalState};
use crate::operations::{RemoteOperationRecord, RemoteOperationState};
use crate::progress::{progress_from_events, TaskPhase};

const SENSITIVE_KEY_PARTS: &[&str] = &[
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "api-key",
    "apikey",
    "authorization",
    "credential",
    "cookie",
];

/// Maximum redacted text size in bytes.
pub const DEFAULT_MAX_TRACE_TEXT_BYTES: usize = 512;

fn truncate_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…[truncated]", &text[..end])
}

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SENSITIVE_KEY_PARTS.iter().any(|part| lower.contains(part))
}

fn redact_value(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                if is_sensitive_key(key) {
                    *child = Value::String("[REDACTED]".to_string());
                } else {
                    redact_value(child);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                redact_value(item);
            }
        }
        Value::String(text) => {
            *text = redact_plain(text);
        }
        _ => {}
    }
}

fn mask_auth_schemes(text: &str) -> String {
    // Mask the credential after `bearer` / `basic` regardless of case or the
    // amount/kind of whitespace between the scheme and the credential.
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let lower = rest.to_ascii_lowercase();
        let mut found: Option<(usize, usize)> = None;
        for scheme in ["bearer", "basic"] {
            let mut search = 0usize;
            while let Some(pos) = lower[search..].find(scheme) {
                let start = search + pos;
                let before_ok = start == 0
                    || !rest[..start]
                        .chars()
                        .last()
                        .is_some_and(|c| c.is_ascii_alphanumeric());
                let scheme_end = start + scheme.len();
                let ws_len: usize = rest[scheme_end..]
                    .chars()
                    .take_while(|c| c.is_whitespace())
                    .map(char::len_utf8)
                    .sum();
                let after_ws = &rest[scheme_end + ws_len..];
                let has_credential = !after_ws.is_empty()
                    && !after_ws.starts_with(';')
                    && !after_ws.starts_with(',');
                if before_ok && ws_len > 0 && has_credential {
                    found = Some((start, scheme_end));
                    break;
                }
                search = start + 1;
            }
            if found.is_some() {
                break;
            }
        }
        let Some((_start, scheme_end)) = found else {
            out.push_str(rest);
            break;
        };
        let ws_len: usize = rest[scheme_end..]
            .chars()
            .take_while(|c| c.is_whitespace())
            .map(char::len_utf8)
            .sum();
        out.push_str(&rest[..scheme_end + ws_len]);
        out.push_str("[REDACTED]");
        let after_cred = &rest[scheme_end + ws_len..];
        let end = after_cred
            .find(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .unwrap_or(after_cred.len());
        cursor += scheme_end + ws_len + end;
    }
    out
}

fn redact_plain(text: &str) -> String {
    let stage = mask_auth_schemes(text);

    // Then mask key=value / key: value pairs (with optional spacing) and
    // `sk-` prefixed tokens.
    fn flush(
        current: &mut String,
        out: &mut String,
        redact_next: &mut bool,
        awaiting_separator: &mut bool,
    ) {
        if current.is_empty() {
            return;
        }
        let segment = std::mem::take(current);
        let trimmed = segment.trim_end_matches([';', ',']);
        let suffix = &segment[trimmed.len()..];
        if *redact_next {
            let lower = trimmed.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "bearer" | "basic" | "digest" | "token" | "negotiate"
            ) {
                // Keep redacting the credential that follows the auth scheme.
                out.push_str(&segment);
                return;
            }
            *redact_next = false;
            out.push_str("[REDACTED]");
            out.push_str(suffix);
            return;
        }
        if *awaiting_separator {
            if trimmed == "=" || trimmed == ":" {
                *awaiting_separator = false;
                *redact_next = true;
                out.push_str(trimmed);
                out.push_str(suffix);
                return;
            }
            *awaiting_separator = false;
        }
        let bare = trimmed.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '(' | '[' | '{' | '<' | ')' | ']' | '}' | '>'
            )
        });
        let redacted = if bare.to_ascii_lowercase().starts_with("sk-") && bare.len() > 3 {
            "[REDACTED]".to_string()
        } else if let Some((key, value)) = trimmed.split_once('=') {
            let key_name = key
                .trim()
                .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
            let value_bare = value
                .trim()
                .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '(' | '[' | '{' | '<'));
            if (is_sensitive_key(key_name) || value_bare.to_ascii_lowercase().starts_with("sk-"))
                && !value.contains("[REDACTED]")
            {
                format!("{key}=[REDACTED]")
            } else {
                trimmed.to_string()
            }
        } else if let Some((key, value)) = trimmed.split_once(':') {
            let key_name = key
                .trim()
                .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
            if is_sensitive_key(key_name) {
                if value.trim().is_empty() {
                    *redact_next = true;
                    format!("{key}:")
                } else {
                    format!("{key}: [REDACTED]")
                }
            } else {
                trimmed.to_string()
            }
        } else if is_sensitive_key(bare) {
            // A bare sensitive key may be followed by a spaced `= value`.
            *awaiting_separator = true;
            trimmed.to_string()
        } else {
            trimmed.to_string()
        };
        out.push_str(&redacted);
        out.push_str(suffix);
    }

    let mut out = String::with_capacity(stage.len());
    let mut current = String::new();
    let mut redact_next = false;
    let mut awaiting_separator = false;
    for ch in stage.chars() {
        if ch.is_whitespace() {
            flush(
                &mut current,
                &mut out,
                &mut redact_next,
                &mut awaiting_separator,
            );
            out.push(ch);
        } else {
            current.push(ch);
        }
    }
    flush(
        &mut current,
        &mut out,
        &mut redact_next,
        &mut awaiting_separator,
    );
    out
}

/// Redacts sensitive values from text or JSON and bounds its length.
pub fn redact_trace_text(input: &str, max_bytes: usize) -> String {
    let redacted = match serde_json::from_str::<Value>(input) {
        Ok(mut value) => {
            redact_value(&mut value);
            serde_json::to_string(&value).unwrap_or_else(|_| redact_plain(input))
        }
        Err(_) => redact_plain(input),
    };
    truncate_bytes(&redacted, max_bytes)
}

fn encode_path_segment(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

/// Extra, non-journal context to project into the trace.
#[derive(Debug, Clone)]
pub struct TraceExtras {
    /// Run owner/tenant, used for action authorization.
    pub owner: Option<String>,
    /// Approval snapshots relevant to the run.
    pub approvals: Vec<ApprovalSnapshot>,
    /// Remote operation records relevant to the run.
    pub operations: Vec<RemoteOperationRecord>,
    /// Evidence reports for the run.
    pub evidence: Vec<EvidenceReport>,
    /// Maximum bytes kept per text detail.
    pub max_text_bytes: usize,
}

impl Default for TraceExtras {
    fn default() -> Self {
        Self {
            owner: None,
            approvals: Vec::new(),
            operations: Vec::new(),
            evidence: Vec::new(),
            max_text_bytes: DEFAULT_MAX_TRACE_TEXT_BYTES,
        }
    }
}

/// Kind of timeline entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceEntryKind {
    /// Run started.
    RunStarted,
    /// Planning/tool step.
    Step,
    /// Tool started.
    ToolStarted,
    /// Tool finished.
    ToolFinished,
    /// Approval event or approval snapshot.
    Approval,
    /// Run paused.
    Pause,
    /// Run resumed.
    Resume,
    /// Run cancelled.
    Cancel,
    /// Run finished.
    Finish,
    /// Run failed.
    Failure,
    /// Artifact produced.
    Artifact,
    /// Remote operation record.
    Operation,
    /// Evidence report.
    Evidence,
    /// Mid-flight input requested.
    InputRequested,
    /// Mid-flight input provided.
    InputProvided,
    /// Recovery/snapshot issue.
    Recovery,
    /// Other lifecycle/custom event.
    Lifecycle,
}

/// One timeline entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceEntry {
    /// Source sequence (journal seq, or 0 for extra records).
    pub seq: u64,
    /// Event time (Unix ms), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_ms: Option<u64>,
    /// Entry kind.
    pub kind: TraceEntryKind,
    /// Short redacted summary.
    pub summary: String,
    /// Redacted detail, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// State label (for example `pending`, `approved`, `verified`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
}

/// Kind of pending action shown in the trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TracePendingKind {
    /// Answer a pending input question.
    AnswerInput,
    /// Confirm or deny an approval.
    ConfirmApproval,
    /// Resolve/verify a remote operation with an unknown or review state.
    ResolveOperation,
}

/// One pending action derived from the run state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TracePendingAction {
    /// Stable action id.
    pub action_id: String,
    /// Action kind.
    pub kind: TracePendingKind,
    /// Expected trace version; submissions from stale pages are rejected.
    pub expected_version: u64,
    /// Human-readable description.
    pub description: String,
    /// Target identifier (request id, approval id or operation id).
    pub target_id: String,
}

/// Complete read-only trace view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceView {
    /// Run id.
    pub run_id: String,
    /// Neutral task phase.
    pub phase: TaskPhase,
    /// Run status label.
    pub status: String,
    /// Optimistic trace version (the next journal sequence; zero before the
    /// first event).
    pub version: u64,
    /// Run owner/tenant, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// Ordered redacted timeline.
    pub entries: Vec<TraceEntry>,
    /// Pending actions that can be submitted through the action gateway.
    pub pending_actions: Vec<TracePendingAction>,
    /// Latest evidence conclusion, when provided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conclusion: Option<EvidenceConclusion>,
    /// Explicit caveats (missing data, redaction, truncation).
    #[serde(default)]
    pub caveats: Vec<String>,
}

impl TraceView {
    /// Renders a deterministic text view (also the no-UI entry point).
    pub fn render_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("run: {}\n", self.run_id));
        out.push_str(&format!("status: {}\n", self.status));
        out.push_str(&format!("phase: {:?}\n", self.phase));
        out.push_str(&format!("version: {}\n", self.version));
        if let Some(owner) = &self.owner {
            out.push_str(&format!("owner: {owner}\n"));
        }
        if let Some(conclusion) = &self.conclusion {
            out.push_str(&format!("evidence: {conclusion:?}\n"));
        }
        out.push_str("\ntimeline:\n");
        for entry in &self.entries {
            let state = entry
                .state
                .as_ref()
                .map(|state| format!(" [{state}]"))
                .unwrap_or_default();
            out.push_str(&format!(
                "- seq={} {:?}{state}: {}\n",
                entry.seq, entry.kind, entry.summary
            ));
            if let Some(detail) = &entry.detail {
                out.push_str(&format!("  detail: {detail}\n"));
            }
        }
        if !self.pending_actions.is_empty() {
            out.push_str("\npending actions:\n");
            for action in &self.pending_actions {
                out.push_str(&format!(
                    "- action_id={} kind={:?} expected_version={} target={} description={}\n",
                    action.action_id,
                    action.kind,
                    action.expected_version,
                    action.target_id,
                    action.description
                ));
            }
        }
        for caveat in &self.caveats {
            out.push_str(&format!("caveat: {caveat}\n"));
        }
        out
    }

    /// Renders an escaped, read-only HTML view with plain POST forms.
    ///
    /// No scripts, inline event handlers, or credentials are emitted. Every
    /// dynamic value is HTML-escaped.
    pub fn render_html(&self) -> String {
        let mut out = String::new();
        out.push_str("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">");
        out.push_str(&format!(
            "<title>Trace {}</title>",
            escape_html(&self.run_id)
        ));
        out.push_str(
            "<style>body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}\
             li{margin:.4rem 0}code{background:#f2f2f2;padding:0 .2rem}form{margin:.8rem 0;padding:.6rem;border:1px solid #ddd}\
             </style></head><body>",
        );
        out.push_str(&format!(
            "<h1>Trace <code>{}</code></h1>",
            escape_html(&self.run_id)
        ));
        out.push_str(&format!(
            "<p>status <code>{}</code> · phase <code>{:?}</code> · version <code>{}</code>",
            escape_html(&self.status),
            self.phase,
            self.version
        ));
        if let Some(owner) = &self.owner {
            out.push_str(&format!(" · owner <code>{}</code>", escape_html(owner)));
        }
        if let Some(conclusion) = &self.conclusion {
            out.push_str(&format!(" · evidence <code>{:?}</code>", conclusion));
        }
        out.push_str("</p>\n<h2>Timeline</h2><ol>");
        for entry in &self.entries {
            out.push_str("<li data-seq=\"");
            out.push_str(&escape_html(&entry.seq.to_string()));
            out.push_str("\" data-kind=\"");
            out.push_str(&escape_html(&format!("{:?}", entry.kind)));
            out.push_str("\"><strong>");
            out.push_str(&escape_html(&entry.summary));
            out.push_str("</strong>");
            if let Some(state) = &entry.state {
                out.push_str(&format!(" <em>[{}]</em>", escape_html(state)));
            }
            if let Some(detail) = &entry.detail {
                out.push_str(&format!("<br><small>{}</small>", escape_html(detail)));
            }
            out.push_str("</li>");
        }
        out.push_str("</ol>\n");
        if !self.pending_actions.is_empty() {
            out.push_str("<h2>Pending actions</h2>");
            for action in &self.pending_actions {
                let form_action = format!("/v1/runs/{}/actions", encode_path_segment(&self.run_id));
                out.push_str(&format!(
                    "<form method=\"post\" action=\"{form_action}\" data-action-id=\"{}\">",
                    escape_html(&action.action_id)
                ));
                out.push_str(&format!("<p>{}</p>", escape_html(&action.description)));
                out.push_str(&format!(
                    "<input type=\"hidden\" name=\"action_id\" value=\"{}\">",
                    escape_html(&action.action_id)
                ));
                out.push_str(&format!(
                    "<input type=\"hidden\" name=\"expected_version\" value=\"{}\">",
                    action.expected_version
                ));
                out.push_str(&format!(
                    "<input type=\"hidden\" name=\"request_id\" value=\"{}\">",
                    escape_html(&action.action_id)
                ));
                out.push_str(&format!(
                    "<label>value <input name=\"value\" data-kind=\"{:?}\"></label> ",
                    action.kind
                ));
                out.push_str("<button type=\"submit\">Submit</button></form>\n");
            }
        }
        for caveat in &self.caveats {
            out.push_str(&format!(
                "<p><small>caveat: {}</small></p>",
                escape_html(caveat)
            ));
        }
        out.push_str("</body></html>\n");
        out
    }
}

fn status_label(events: &[RunEvent], queue: Option<&RunRequestStatus>) -> String {
    match queue {
        Some(RunRequestStatus::Paused) => return "paused".to_string(),
        Some(RunRequestStatus::Cancelled) => return "cancelled".to_string(),
        Some(RunRequestStatus::Queued) if events.is_empty() => return "queued".to_string(),
        Some(RunRequestStatus::Leased { .. }) if events.is_empty() => return "running".to_string(),
        Some(RunRequestStatus::Completed) if events.is_empty() => return "succeeded".to_string(),
        _ => {}
    }
    match lc_agents::durable::status_from_events(events) {
        lc_agents::durable::RunStatus::Running => "running",
        lc_agents::durable::RunStatus::Succeeded => "succeeded",
        lc_agents::durable::RunStatus::Failed => "failed",
        lc_agents::durable::RunStatus::Paused => "paused",
        lc_agents::durable::RunStatus::Cancelled => "cancelled",
        lc_agents::durable::RunStatus::Unknown => "unknown",
    }
    .to_string()
}

/// Projects journal events and extra records into a read-only trace view.
pub fn build_trace(run_id: &str, events: &[RunEvent], extras: &TraceExtras) -> TraceView {
    build_trace_with_queue(run_id, events, None, extras)
}

/// Projects journal events, queue state and extra records into a read-only
/// trace view. Queue state is used for runs that have not produced a journal
/// event yet (for example a queued or queue-paused run).
pub fn build_trace_with_queue(
    run_id: &str,
    events: &[RunEvent],
    queue: Option<&RunRequestStatus>,
    extras: &TraceExtras,
) -> TraceView {
    let max_bytes = extras.max_text_bytes;
    let clean = |text: &str| redact_trace_text(text, max_bytes);
    let progress = progress_from_events(run_id, events, queue);
    let version = events
        .iter()
        .map(|event| event.seq.saturating_add(1))
        .max()
        .unwrap_or(0);
    let mut entries = Vec::new();
    let mut caveats = Vec::new();
    let mut truncated_any = false;
    let mut redacted_any = false;
    let mut push_detail = |raw: &str| -> Option<String> {
        let cleaned = clean(raw);
        if cleaned.contains("[REDACTED]") {
            redacted_any = true;
        }
        if cleaned.contains("[truncated]") {
            truncated_any = true;
        }
        Some(cleaned)
    };

    for event in events {
        let (kind, summary, detail_raw, state): (
            TraceEntryKind,
            String,
            Option<String>,
            Option<String>,
        ) = match &event.event {
            RunEventKind::RunStarted { input, agent, .. } => (
                TraceEntryKind::RunStarted,
                format!(
                    "run started{}",
                    agent
                        .as_ref()
                        .map_or_else(String::new, |a| format!(" ({a})"))
                ),
                Some(input.clone()),
                None,
            ),
            RunEventKind::RunClaimed { worker, fence, .. } => (
                TraceEntryKind::Lifecycle,
                format!("claimed by {worker} (fence {fence})"),
                None,
                None,
            ),
            RunEventKind::Plan {
                iteration,
                actions,
                output,
            } => (
                TraceEntryKind::Step,
                if output.is_some() {
                    format!("plan iteration {iteration}: finish")
                } else {
                    format!("plan iteration {iteration}: {} action(s)", actions.len())
                },
                actions
                    .first()
                    .map(|action| format!("next tool: {}", action.tool)),
                None,
            ),
            RunEventKind::ToolStarted { tool, input, .. } => (
                TraceEntryKind::ToolStarted,
                format!("tool started: {tool}"),
                Some(input.clone()),
                Some("started".to_string()),
            ),
            RunEventKind::ToolFinished {
                tool,
                observation,
                error,
                ..
            } => (
                TraceEntryKind::ToolFinished,
                format!("tool finished: {tool}"),
                observation.clone().or_else(|| error.clone()),
                Some(if error.is_some() { "failed" } else { "ok" }.to_string()),
            ),
            RunEventKind::StepApplied {
                action,
                observation,
                executed,
            } => (
                TraceEntryKind::Step,
                format!("step applied: {}", action.tool),
                Some(observation.clone()),
                Some(if *executed { "executed" } else { "observed" }.to_string()),
            ),
            RunEventKind::ApprovalRequested { tool, .. } => (
                TraceEntryKind::Approval,
                format!("approval requested: {tool}"),
                None,
                Some("pending".to_string()),
            ),
            RunEventKind::ApprovalDecided {
                tool_call_id,
                approved,
                decision,
            } => (
                TraceEntryKind::Approval,
                format!(
                    "approval decided: {}",
                    tool_call_id.as_deref().unwrap_or("tool call")
                ),
                decision.as_ref().map(|decision| format!("{decision:?}")),
                Some(if *approved { "approved" } else { "denied" }.to_string()),
            ),
            RunEventKind::ChildSpawned {
                child_run_id,
                agent,
                task,
            } => (
                TraceEntryKind::Lifecycle,
                format!("child {child_run_id} spawned ({agent})"),
                Some(task.clone()),
                None,
            ),
            RunEventKind::ChildFinished {
                child_run_id,
                status,
                output,
            } => (
                TraceEntryKind::Lifecycle,
                format!("child {child_run_id} finished: {status:?}"),
                output.clone(),
                None,
            ),
            RunEventKind::RunPaused { reason } => (
                TraceEntryKind::Pause,
                "run paused".to_string(),
                Some(reason.clone()),
                Some("paused".to_string()),
            ),
            RunEventKind::RunResumed { reason } => (
                TraceEntryKind::Resume,
                "run resumed".to_string(),
                Some(reason.clone()),
                Some("running".to_string()),
            ),
            RunEventKind::RunCancelled { reason } => (
                TraceEntryKind::Cancel,
                "run cancelled".to_string(),
                Some(reason.clone()),
                Some("cancelled".to_string()),
            ),
            RunEventKind::RecoveryDataIncomplete { reason } => (
                TraceEntryKind::Recovery,
                "recovery data incomplete".to_string(),
                Some(reason.clone()),
                Some("incomplete".to_string()),
            ),
            RunEventKind::RunFinished {
                output,
                tool_calls,
                tokens,
            } => {
                let mut detail = output.clone();
                if let Some(tokens) = tokens {
                    detail.push_str(&format!(" | usage: {tokens} tokens"));
                }
                (
                    TraceEntryKind::Finish,
                    format!("run finished ({tool_calls} tool calls)"),
                    Some(detail),
                    Some("succeeded".to_string()),
                )
            }
            RunEventKind::RunFailed { error } => (
                TraceEntryKind::Failure,
                "run failed".to_string(),
                Some(error.clone()),
                Some("failed".to_string()),
            ),
            RunEventKind::Custom { name, payload } => match name.as_str() {
                "artifact" => (
                    TraceEntryKind::Artifact,
                    "artifact produced".to_string(),
                    Some(payload.to_string()),
                    None,
                ),
                "task_input_required" => (
                    TraceEntryKind::InputRequested,
                    "input required".to_string(),
                    Some(payload.to_string()),
                    Some("pending".to_string()),
                ),
                "task_input_provided" => (
                    TraceEntryKind::InputProvided,
                    "input provided".to_string(),
                    Some(payload.to_string()),
                    None,
                ),
                "environment_snapshot_failed" => (
                    TraceEntryKind::Recovery,
                    "environment snapshot failed".to_string(),
                    Some(payload.to_string()),
                    Some("failed".to_string()),
                ),
                other => (
                    TraceEntryKind::Lifecycle,
                    format!("custom event: {other}"),
                    Some(payload.to_string()),
                    None,
                ),
            },
        };
        entries.push(TraceEntry {
            seq: event.seq,
            at_ms: Some(event.at_ms),
            kind,
            summary: clean(&summary),
            detail: detail_raw.as_deref().and_then(&mut push_detail),
            state,
        });
    }

    for approval in &extras.approvals {
        let state = match approval.state {
            ApprovalState::Pending => "pending",
            ApprovalState::Approved => "approved",
            ApprovalState::Denied => "denied",
            ApprovalState::Expired => "expired",
            ApprovalState::Invalidated => "invalidated",
            ApprovalState::Consumed => "consumed",
        };
        entries.push(TraceEntry {
            seq: 0,
            at_ms: Some(approval.created_at_ms),
            kind: TraceEntryKind::Approval,
            summary: clean(&format!(
                "approval {} for {}",
                approval.approval_id, approval.action
            )),
            detail: Some(clean(&format!(
                "tenant={} subject={} resource={}@{} policy={}",
                approval.tenant,
                approval.subject,
                approval.resource_id,
                approval.resource_version,
                approval.policy_version
            ))),
            state: Some(state.to_string()),
        });
    }
    for operation in &extras.operations {
        let state = format!("{:?}", operation.state);
        entries.push(TraceEntry {
            seq: 0,
            at_ms: Some(operation.updated_at_ms),
            kind: TraceEntryKind::Operation,
            summary: clean(&format!(
                "operation {} on {}",
                operation.operation_id, operation.service
            )),
            detail: operation
                .observation
                .clone()
                .or_else(|| operation.error.clone())
                .map(|text| clean(&text)),
            state: Some(state),
        });
    }
    let mut conclusion = None;
    for report in &extras.evidence {
        conclusion = Some(report.conclusion);
        entries.push(TraceEntry {
            seq: 0,
            at_ms: None,
            kind: TraceEntryKind::Evidence,
            summary: clean(&format!(
                "evidence report: {:?} ({} checks)",
                report.conclusion,
                report.checks.len()
            )),
            detail: Some(clean(&report.summary_line())),
            state: Some(format!("{:?}", report.conclusion)),
        });
    }
    if extras.owner.is_none() {
        caveats.push(
            "run owner is unknown; trace actions follow the service-level actor rules (single-tenant default or configured trusted actor)"
                .to_string(),
        );
    }
    if redacted_any {
        caveats.push("sensitive values were redacted".to_string());
    }
    if truncated_any {
        caveats.push(format!("details were truncated to {max_bytes} bytes"));
    }

    let mut pending_actions = Vec::new();
    let mut seen_actions = std::collections::BTreeSet::new();
    let terminal = matches!(
        progress.phase,
        TaskPhase::Succeeded | TaskPhase::Failed | TaskPhase::Cancelled
    );
    if !terminal {
        if let Some(question) = &progress.open_question {
            let target = if question.request_id.is_empty() {
                "pending".to_string()
            } else {
                question.request_id.clone()
            };
            let action_id = format!("answer:{target}");
            if seen_actions.insert(action_id.clone()) {
                pending_actions.push(TracePendingAction {
                    action_id,
                    kind: TracePendingKind::AnswerInput,
                    expected_version: version,
                    description: clean(&question.question),
                    target_id: target,
                });
            }
        }
        if let Some(approval) = &progress.pending_approval {
            let target = approval
                .tool_call_id
                .clone()
                .unwrap_or_else(|| approval.tool.clone());
            let action_id = format!("approval:{target}");
            if seen_actions.insert(action_id.clone()) {
                pending_actions.push(TracePendingAction {
                    action_id,
                    kind: TracePendingKind::ConfirmApproval,
                    expected_version: version,
                    description: format!("approve tool '{}'?", approval.tool),
                    target_id: target,
                });
            }
        }
        for approval in &extras.approvals {
            if approval.state == ApprovalState::Pending {
                let action_id = format!("approval:{}", approval.approval_id);
                if seen_actions.insert(action_id.clone()) {
                    pending_actions.push(TracePendingAction {
                        action_id,
                        kind: TracePendingKind::ConfirmApproval,
                        expected_version: version,
                        description: format!(
                            "decide approval '{}' for {}",
                            approval.approval_id, approval.action
                        ),
                        target_id: approval.approval_id.clone(),
                    });
                }
            }
        }
    }
    for operation in &extras.operations {
        if matches!(
            operation.state,
            RemoteOperationState::Unknown
                | RemoteOperationState::NeedsReview
                | RemoteOperationState::CancelPending
        ) {
            let action_id = format!("operation:{}", operation.operation_id);
            if seen_actions.insert(action_id.clone()) {
                pending_actions.push(TracePendingAction {
                    action_id,
                    kind: TracePendingKind::ResolveOperation,
                    expected_version: version,
                    description: format!(
                        "verify remote operation '{}' on {}",
                        operation.operation_id, operation.service
                    ),
                    target_id: operation.operation_id.clone(),
                });
            }
        }
    }

    TraceView {
        run_id: run_id.to_string(),
        phase: progress.phase,
        status: status_label(events, queue),
        version,
        owner: extras.owner.clone(),
        entries,
        pending_actions,
        conclusion,
        caveats,
    }
}

/// Submission channel. The resulting state is identical across channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionChannel {
    /// Interactive HTML page.
    Ui,
    /// Text-only form/CLI.
    Text,
    /// Direct API call.
    Api,
}

/// Action submission through the trace gateway.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceActionRequest {
    /// Pending action id from the trace view.
    pub action_id: String,
    /// Trace version the caller saw (rejects stale pages).
    pub expected_version: u64,
    /// Caller-generated idempotency key.
    pub request_id: String,
    /// Channel used to submit.
    pub channel: ActionChannel,
    /// Submitted value (answer text, `approve`/`deny` or operation resolution).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

impl TraceActionRequest {
    /// Creates a request.
    pub fn new(
        action_id: impl Into<String>,
        expected_version: u64,
        request_id: impl Into<String>,
        channel: ActionChannel,
    ) -> Self {
        Self {
            action_id: action_id.into(),
            expected_version,
            request_id: request_id.into(),
            channel,
            value: None,
        }
    }

    /// Sets the submitted value.
    pub fn with_value(mut self, value: impl Into<String>) -> Self {
        self.value = Some(value.into());
        self
    }
}

/// Status of an accepted action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceActionStatus {
    /// First submission accepted.
    Accepted,
    /// Duplicate `request_id`; original result returned, no new operation.
    Duplicate,
}

/// Result of a submitted action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceActionResult {
    /// Idempotency key.
    pub request_id: String,
    /// Pending action id.
    pub action_id: String,
    /// Channel used.
    pub channel: ActionChannel,
    /// Accepted or duplicate.
    pub status: TraceActionStatus,
    /// Version after the action (same for duplicates).
    pub resulting_version: u64,
    /// Channel-independent outcome message.
    pub message: String,
}

/// Errors returned by the action gateway.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TraceActionError {
    /// Caller is not authenticated or does not own the run.
    #[error("action rejected: caller is not authorized for this run")]
    Unauthorized,
    /// The page's expected version does not match the current trace version.
    #[error(
        "action rejected: stale page (expected version {expected}, current version {current})"
    )]
    StalePage {
        /// Version the caller sent.
        expected: u64,
        /// Current trace version.
        current: u64,
    },
    /// The action does not exist in the trace view.
    #[error("action rejected: unknown pending action '{0}'")]
    UnknownAction(String),
    /// The submitted value is missing or invalid for this action kind.
    #[error("action rejected: {0}")]
    InvalidValue(String),
}

/// Idempotent action gateway shared by UI and text submissions.
#[derive(Debug, Default)]
pub struct TraceActionLog {
    results: HashMap<String, StoredAction>,
}

#[derive(Debug, Clone)]
struct StoredAction {
    fingerprint: String,
    result: TraceActionResult,
}

fn action_fingerprint(request: &TraceActionRequest) -> String {
    format!(
        "{}\0{}",
        request.action_id,
        request.value.as_deref().map(str::trim).unwrap_or("")
    )
}

impl TraceActionLog {
    /// Creates an empty action log.
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates and records an action submission.
    ///
    /// Order of checks: authorization, duplicate `request_id`, stale version,
    /// pending action existence, value validity. A duplicate `request_id`
    /// returns the original result (`status = Duplicate`) and never creates a
    /// second operation.
    pub fn submit(
        &mut self,
        view: &TraceView,
        actor: Option<&str>,
        request: TraceActionRequest,
    ) -> Result<TraceActionResult, TraceActionError> {
        match (&view.owner, actor) {
            (Some(owner), Some(actor)) if owner == actor => {}
            (None, Some(actor)) if !actor.trim().is_empty() => {}
            _ => return Err(TraceActionError::Unauthorized),
        }
        if request.request_id.trim().is_empty() {
            return Err(TraceActionError::InvalidValue(
                "request_id must not be empty".to_string(),
            ));
        }
        let fingerprint = action_fingerprint(&request);
        if let Some(existing) = self.results.get(&request.request_id) {
            if existing.fingerprint != fingerprint {
                return Err(TraceActionError::InvalidValue(
                    "request_id was already used with a different action or value".to_string(),
                ));
            }
            let mut duplicate = existing.result.clone();
            duplicate.status = TraceActionStatus::Duplicate;
            duplicate.channel = request.channel;
            return Ok(duplicate);
        }
        if request.expected_version != view.version {
            return Err(TraceActionError::StalePage {
                expected: request.expected_version,
                current: view.version,
            });
        }
        let Some(pending) = view
            .pending_actions
            .iter()
            .find(|action| action.action_id == request.action_id)
        else {
            return Err(TraceActionError::UnknownAction(request.action_id));
        };
        let value = request.value.as_deref().map(str::trim).unwrap_or("");
        match pending.kind {
            TracePendingKind::AnswerInput => {
                if value.is_empty() {
                    return Err(TraceActionError::InvalidValue(
                        "answer must not be empty".to_string(),
                    ));
                }
            }
            TracePendingKind::ConfirmApproval => {
                if !matches!(value, "approve" | "deny") {
                    return Err(TraceActionError::InvalidValue(
                        "approval value must be 'approve' or 'deny'".to_string(),
                    ));
                }
            }
            TracePendingKind::ResolveOperation => {
                if !matches!(
                    value,
                    "succeeded" | "failed" | "unknown" | "needs_review" | "cancelled"
                ) {
                    return Err(TraceActionError::InvalidValue(
                        "operation value must be succeeded, failed, unknown, needs_review or cancelled"
                            .to_string(),
                    ));
                }
            }
        }
        let result = TraceActionResult {
            request_id: request.request_id.clone(),
            action_id: request.action_id,
            channel: request.channel,
            status: TraceActionStatus::Accepted,
            resulting_version: view.version + 1,
            message: "accepted".to_string(),
        };
        self.results.insert(
            request.request_id,
            StoredAction {
                fingerprint,
                result: result.clone(),
            },
        );
        Ok(result)
    }

    /// Returns the recorded result for a request id, if any.
    pub fn result_for(&self, request_id: &str) -> Option<&TraceActionResult> {
        self.results.get(request_id).map(|stored| &stored.result)
    }

    /// Removes a previously accepted result when the downstream action
    /// dispatch fails, allowing the caller to retry with the same request id.
    pub fn rollback(&mut self, request_id: &str) -> Option<TraceActionResult> {
        self.results.remove(request_id).map(|stored| stored.result)
    }

    /// Updates the stored resulting version after the downstream action and
    /// its durable trace record have both been appended.
    pub fn update_result_version(
        &mut self,
        request_id: &str,
        resulting_version: u64,
    ) -> Option<TraceActionResult> {
        let stored = self.results.get_mut(request_id)?;
        stored.result.resulting_version = resulting_version;
        Some(stored.result.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::durable::ToolOutcome;
    use lc_agents::{AgentAction, ToolInput};
    use serde_json::json;

    fn event(seq: u64, event: RunEventKind) -> RunEvent {
        RunEvent {
            run_id: "run-1".to_string(),
            root_run_id: "run-1".to_string(),
            parent_run_id: None,
            seq,
            at_ms: 1_000 + seq,
            event,
        }
    }

    fn sample_events() -> Vec<RunEvent> {
        vec![
            event(
                1,
                RunEventKind::RunStarted {
                    input: "inspect project".to_string(),
                    agent: Some("worker".to_string()),
                    fork_of: None,
                },
            ),
            event(
                2,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "fetch".to_string(),
                    input: r#"{"url":"https://example.test","api_key":"sk-supersecret"}"#
                        .to_string(),
                },
            ),
            event(
                3,
                RunEventKind::ToolFinished {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "fetch".to_string(),
                    outcome: ToolOutcome::Ok,
                    observation: Some("status 200".to_string()),
                    error: None,
                },
            ),
            event(
                4,
                RunEventKind::StepApplied {
                    action: AgentAction {
                        tool: "fetch".to_string(),
                        tool_input: ToolInput::String {
                            value: "x".to_string(),
                        },
                        log: String::new(),
                        tool_call_id: Some("call-1".to_string()),
                        server_executed: false,
                    },
                    observation: "status 200".to_string(),
                    executed: true,
                },
            ),
        ]
    }

    fn waiting_input_events() -> Vec<RunEvent> {
        let mut events = sample_events();
        events.push(event(
            5,
            RunEventKind::Custom {
                name: "task_input_required".to_string(),
                payload: json!({"request_id": "q-1", "question": "Which scope <b>?</b>"}),
            },
        ));
        events
    }

    fn finished_events() -> Vec<RunEvent> {
        let mut events = sample_events();
        events.push(event(
            5,
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: Some(120),
            },
        ));
        events
    }

    fn extras_finished() -> TraceExtras {
        TraceExtras {
            owner: Some("tenant-a".to_string()),
            max_text_bytes: 4096,
            ..TraceExtras::default()
        }
    }

    #[test]
    fn terminal_runs_do_not_expose_input_or_approval_actions() {
        let mut events = waiting_input_events();
        events.push(event(
            6,
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ));
        let view = build_trace("run-1", &events, &TraceExtras::default());
        assert!(view.pending_actions.is_empty());
    }

    #[test]
    fn trace_projects_steps_tokens_and_pending_input_without_secrets() {
        let view = build_trace("run-1", &waiting_input_events(), &extras_finished());
        assert_eq!(view.phase, TaskPhase::WaitingInput);
        assert_eq!(view.version, 6);
        assert!(view
            .entries
            .iter()
            .any(|entry| entry.kind == TraceEntryKind::ToolStarted));
        // Secret was redacted from the timeline detail.
        let all_text = view.render_text();
        assert!(!all_text.contains("sk-supersecret"));
        assert!(all_text.contains("[REDACTED]"));
        // Pending question is exposed with a stable action id and the version.
        assert_eq!(view.pending_actions.len(), 1);
        let action = &view.pending_actions[0];
        assert_eq!(action.action_id, "answer:q-1");
        assert_eq!(action.kind, TracePendingKind::AnswerInput);
        assert_eq!(action.expected_version, 6);

        // Finished run shows completion and token usage.
        let finished = build_trace("run-1", &finished_events(), &extras_finished());
        assert_eq!(finished.phase, TaskPhase::Succeeded);
        assert!(finished.entries.iter().any(|entry| {
            entry.kind == TraceEntryKind::Finish
                && entry.detail.as_deref().unwrap_or("").contains("120 tokens")
        }));
    }

    #[test]
    fn html_and_text_views_escape_and_carry_same_facts() {
        let mut events = waiting_input_events();
        // Inject a script tag and attribute break-out attempt in the question.
        events.push(event(
            6,
            RunEventKind::Custom {
                name: "task_input_required".to_string(),
                payload: json!({"request_id": "q-2", "question": "<script>alert(1)</script> \" onmouseover=\"x"}),
            },
        ));
        let view = build_trace("run-1", &events, &extras_finished());
        let html = view.render_html();
        let text = view.render_text();
        assert!(!html.contains("<script"));
        assert!(!html.contains("onmouseover=\"x\""));
        assert!(html.contains("&lt;script&gt;"));
        assert!(html.contains(&format!("value=\"{}\"", view.version)));
        assert!(text.contains(&format!("expected_version={}", view.version)));
        for action in &view.pending_actions {
            assert!(text.contains(&action.action_id));
            assert!(html.contains(&action.action_id));
        }
        // No credentials appear in either view.
        let approval = ApprovalSnapshot {
            approval_id: "appr-1".to_string(),
            tenant: "tenant-a".to_string(),
            subject: "alice".to_string(),
            run_id: Some("run-1".to_string()),
            action: "publish".to_string(),
            params_hash: "hash".to_string(),
            resource_id: "report".to_string(),
            resource_version: "v2".to_string(),
            policy_version: "p1".to_string(),
            operation_id: "op-1".to_string(),
            expires_at_ms: 99_999,
            state: ApprovalState::Pending,
            verdict: None,
            decided_by: None,
            consumed_by_operation_id: None,
            created_at_ms: 10,
            updated_at_ms: 10,
            revision: 1,
        };
        let extras = TraceExtras {
            owner: Some("tenant-a".to_string()),
            approvals: vec![approval],
            ..TraceExtras::default()
        };
        let view = build_trace("run-1", &waiting_input_events(), &extras);
        let html = view.render_html();
        assert!(view
            .pending_actions
            .iter()
            .any(|action| action.kind == TracePendingKind::ConfirmApproval));
        assert!(html.contains("method=\"post\""));
        assert!(!html.to_lowercase().contains("authorization:"));
        assert!(!html.contains("sk-"));
    }

    #[test]
    fn ui_and_text_channels_produce_identical_results() {
        let view = build_trace("run-1", &waiting_input_events(), &extras_finished());
        let action = view.pending_actions[0].clone();
        let mut ui_log = TraceActionLog::new();
        let ui = ui_log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-ui",
                    ActionChannel::Ui,
                )
                .with_value("full scope"),
            )
            .unwrap();
        let mut text_log = TraceActionLog::new();
        let text = text_log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-text",
                    ActionChannel::Text,
                )
                .with_value("full scope"),
            )
            .unwrap();
        assert_eq!(ui.status, TraceActionStatus::Accepted);
        assert_eq!(text.status, TraceActionStatus::Accepted);
        assert_eq!(ui.resulting_version, text.resulting_version);
        assert_eq!(ui.message, text.message);
        assert_eq!(ui.resulting_version, view.version + 1);
    }

    #[test]
    fn stale_duplicate_and_unauthorized_submissions_are_blocked() {
        let view = build_trace("run-1", &waiting_input_events(), &extras_finished());
        let action = view.pending_actions[0].clone();
        let mut log = TraceActionLog::new();

        // Unauthorized tenant and missing actor.
        let error = log
            .submit(
                &view,
                Some("tenant-b"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-1",
                    ActionChannel::Ui,
                )
                .with_value("x"),
            )
            .unwrap_err();
        assert_eq!(error, TraceActionError::Unauthorized);
        let error = log
            .submit(
                &view,
                None,
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-1",
                    ActionChannel::Ui,
                )
                .with_value("x"),
            )
            .unwrap_err();
        assert_eq!(error, TraceActionError::Unauthorized);

        // Stale page version.
        let error = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version - 1,
                    "req-2",
                    ActionChannel::Ui,
                )
                .with_value("x"),
            )
            .unwrap_err();
        assert!(matches!(error, TraceActionError::StalePage { .. }));

        // Invalid value.
        let error = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-3",
                    ActionChannel::Text,
                )
                .with_value("  "),
            )
            .unwrap_err();
        assert!(matches!(error, TraceActionError::InvalidValue(_)));

        // First submission accepted.
        let first = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-4",
                    ActionChannel::Ui,
                )
                .with_value("scope B"),
            )
            .unwrap();
        assert_eq!(first.status, TraceActionStatus::Accepted);
        // Duplicate submission returns the original result and triggers no new operation.
        let duplicate = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-4",
                    ActionChannel::Text,
                )
                .with_value("scope B"),
            )
            .unwrap();
        assert_eq!(duplicate.status, TraceActionStatus::Duplicate);
        assert_eq!(duplicate.resulting_version, first.resulting_version);
        assert_eq!(
            log.result_for("req-4").unwrap().resulting_version,
            view.version + 1
        );
    }

    #[test]
    fn operation_and_evidence_records_are_projected_into_pending_actions() {
        let operation = RemoteOperationRecord {
            operation_id: "op-1".to_string(),
            tenant: "tenant-a".to_string(),
            service: "svc".to_string(),
            run_id: "run-1".to_string(),
            params_hash: "h".to_string(),
            verification: crate::operations::VerificationCapability::default(),
            handle: None,
            state: RemoteOperationState::Unknown,
            owner_id: None,
            owner_fence: 1,
            revision: 1,
            observation: None,
            error: None,
            first_attempt_at_ms: 1,
            cancel_requested_at_ms: None,
            related_operation_id: None,
            updated_at_ms: 2,
        };
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            crate::evidence::ExecutionState::Confirmed,
            None,
            vec![crate::evidence::EvidenceCheck::unverifiable(
                "check-1",
                "v1",
                "v2",
                "verifier threw",
            )],
        );
        let extras = TraceExtras {
            owner: Some("tenant-a".to_string()),
            operations: vec![operation],
            evidence: vec![report],
            ..TraceExtras::default()
        };
        let view = build_trace("run-1", &waiting_input_events(), &extras);
        assert_eq!(view.conclusion, Some(EvidenceConclusion::Unverifiable));
        let pending = view
            .pending_actions
            .iter()
            .find(|action| action.kind == TracePendingKind::ResolveOperation)
            .expect("operation pending action");
        assert_eq!(pending.action_id, "operation:op-1");

        let mut log = TraceActionLog::new();
        let result = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new(
                    &pending.action_id,
                    view.version,
                    "req-op",
                    ActionChannel::Text,
                )
                .with_value("succeeded"),
            )
            .unwrap();
        assert_eq!(result.status, TraceActionStatus::Accepted);
    }

    #[test]
    fn queue_state_is_reflected_for_runs_without_journal_events() {
        let extras = TraceExtras::default();
        let queued =
            build_trace_with_queue("run-queued", &[], Some(&RunRequestStatus::Queued), &extras);
        assert_eq!(queued.status, "queued");
        assert_eq!(queued.phase, TaskPhase::Queued);
        let paused =
            build_trace_with_queue("run-paused", &[], Some(&RunRequestStatus::Paused), &extras);
        assert_eq!(paused.status, "paused");
        assert_eq!(paused.phase, TaskPhase::Paused);
    }

    #[test]
    fn empty_request_id_is_rejected() {
        let view = TraceView {
            run_id: "run-1".to_string(),
            phase: TaskPhase::WaitingInput,
            status: "running".to_string(),
            version: 1,
            owner: Some("tenant-a".to_string()),
            entries: Vec::new(),
            pending_actions: vec![TracePendingAction {
                action_id: "answer:q-1".to_string(),
                kind: TracePendingKind::AnswerInput,
                expected_version: 1,
                description: "scope?".to_string(),
                target_id: "q-1".to_string(),
            }],
            conclusion: None,
            caveats: Vec::new(),
        };
        let mut log = TraceActionLog::new();
        let request = TraceActionRequest::new("answer:q-1", 1, "   ", ActionChannel::Ui)
            .with_value("scope B");
        assert!(matches!(
            log.submit(&view, Some("tenant-a"), request),
            Err(TraceActionError::InvalidValue(_))
        ));
    }

    #[test]
    fn failed_dispatch_can_rollback_and_retry_same_request_id() {
        let view = TraceView {
            run_id: "run-1".to_string(),
            phase: TaskPhase::WaitingInput,
            status: "running".to_string(),
            version: 3,
            owner: Some("tenant-a".to_string()),
            entries: Vec::new(),
            pending_actions: vec![TracePendingAction {
                action_id: "answer:q-1".to_string(),
                kind: TracePendingKind::AnswerInput,
                expected_version: 3,
                description: "scope?".to_string(),
                target_id: "q-1".to_string(),
            }],
            conclusion: None,
            caveats: Vec::new(),
        };
        let mut log = TraceActionLog::new();
        let request = TraceActionRequest::new("answer:q-1", 3, "req-retry", ActionChannel::Ui)
            .with_value("scope B");
        let first = log
            .submit(&view, Some("tenant-a"), request.clone())
            .unwrap();
        assert_eq!(first.status, TraceActionStatus::Accepted);
        log.rollback("req-retry");
        assert!(log.result_for("req-retry").is_none());
        let retried = log.submit(&view, Some("tenant-a"), request).unwrap();
        assert_eq!(retried.status, TraceActionStatus::Accepted);
    }

    #[test]
    fn redaction_handles_json_keys_bearer_and_plain_kv() {
        let json = redact_trace_text(
            r#"{"api_key":"sk-123456","nested":{"password":"hunter2","ok":"visible"},"Authorization":"Bearer abc123"}"#,
            4096,
        );
        assert!(!json.contains("sk-123456"));
        assert!(!json.contains("hunter2"));
        assert!(!json.contains("abc123"));
        assert!(json.contains("visible"));
        let plain = redact_trace_text(
            "Authorization: Bearer abc123; api_key=supersecret; token=tok999; normal=value",
            4096,
        );
        assert!(!plain.contains("abc123"));
        assert!(!plain.contains("supersecret"));
        assert!(!plain.contains("tok999"));
        assert!(plain.contains("normal=value"));
        let plain = redact_trace_text(
            "authorization: bearer lowersecret; token: colonsecret; password: hunter2; normal: visible",
            4096,
        );
        assert!(!plain.contains("lowersecret"));
        assert!(!plain.contains("colonsecret"));
        assert!(!plain.contains("hunter2"));
        assert!(plain.contains("normal: visible"));
        let truncated = redact_trace_text(&"a".repeat(100), 10);
        assert!(truncated.len() <= 30);
        assert!(truncated.ends_with("[truncated]"));
    }

    #[test]
    fn redaction_handles_auth_scheme_variants_and_spaced_kv() {
        let double_space =
            redact_trace_text("Authorization: Bearer  double-space-secret; next", 4096);
        assert!(!double_space.contains("double-space-secret"));
        assert!(double_space.contains("next"));

        let tab = redact_trace_text("bearer\tsecret-tab-token; keep", 4096);
        assert!(!tab.contains("secret-tab-token"));
        assert!(tab.contains("keep"));

        let basic = redact_trace_text("Authorization: Basic dXNlcjpwYXNz; normal", 4096);
        assert!(!basic.contains("dXNlcjpwYXNz"));
        assert!(basic.contains("normal"));

        let spaced = redact_trace_text("password = hunter2; visible = yes", 4096);
        assert!(!spaced.contains("hunter2"));
        assert!(spaced.contains("visible = yes"));

        let spaced_key = redact_trace_text("API_KEY = spaced-secret; ok", 4096);
        assert!(!spaced_key.contains("spaced-secret"));
        assert!(spaced_key.contains("ok"));
    }

    #[test]
    fn duplicate_request_id_must_match_action_and_value() {
        let view = TraceView {
            run_id: "run-1".to_string(),
            phase: TaskPhase::WaitingInput,
            status: "running".to_string(),
            version: 1,
            owner: Some("tenant-a".to_string()),
            entries: Vec::new(),
            pending_actions: vec![TracePendingAction {
                action_id: "answer:q-1".to_string(),
                kind: TracePendingKind::AnswerInput,
                expected_version: 1,
                description: "scope?".to_string(),
                target_id: "q-1".to_string(),
            }],
            conclusion: None,
            caveats: Vec::new(),
        };
        let mut log = TraceActionLog::new();
        let first = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new("answer:q-1", 1, "req-1", ActionChannel::Ui)
                    .with_value("scope B"),
            )
            .unwrap();
        assert_eq!(first.status, TraceActionStatus::Accepted);

        let same = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new("answer:q-1", 1, "req-1", ActionChannel::Text)
                    .with_value("scope B"),
            )
            .unwrap();
        assert_eq!(same.status, TraceActionStatus::Duplicate);

        let different_value = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new("answer:q-1", 1, "req-1", ActionChannel::Ui)
                    .with_value("scope C"),
            )
            .unwrap_err();
        assert!(matches!(different_value, TraceActionError::InvalidValue(_)));

        let different_action = log
            .submit(
                &view,
                Some("tenant-a"),
                TraceActionRequest::new("answer:q-2", 1, "req-1", ActionChannel::Ui)
                    .with_value("scope B"),
            )
            .unwrap_err();
        assert!(matches!(
            different_action,
            TraceActionError::InvalidValue(_)
        ));
    }

    #[test]
    fn html_form_action_percent_encodes_run_id() {
        let view = TraceView {
            run_id: "run a?b#c".to_string(),
            phase: TaskPhase::WaitingInput,
            status: "running".to_string(),
            version: 1,
            owner: None,
            entries: Vec::new(),
            pending_actions: vec![TracePendingAction {
                action_id: "answer:q-1".to_string(),
                kind: TracePendingKind::AnswerInput,
                expected_version: 1,
                description: "scope?".to_string(),
                target_id: "q-1".to_string(),
            }],
            conclusion: None,
            caveats: Vec::new(),
        };
        let html = view.render_html();
        assert!(html.contains("action=\"/v1/runs/run%20a%3Fb%23c/actions\""));
        assert!(!html.contains("run a?b#c/actions"));
    }

    #[test]
    fn redaction_masks_quoted_and_punctuated_secret_tokens() {
        let quoted = redact_trace_text(
            "token is \"sk-quoted-secret\" and ('sk-paren-secret')",
            4096,
        );
        assert!(!quoted.contains("sk-quoted-secret"));
        assert!(!quoted.contains("sk-paren-secret"));
        let assigned = redact_trace_text("public_key=\"sk-assigned-secret\"", 4096);
        assert!(!assigned.contains("sk-assigned-secret"));
        let colon = redact_trace_text("secret: 'sk-quoted-value'", 4096);
        assert!(!colon.contains("sk-quoted-value"));
        // Ordinary text without secrets is preserved.
        let plain = redact_trace_text("normal text with quotes \"hello\"", 4096);
        assert!(plain.contains("hello"));
    }

    #[test]
    fn ownerless_caveat_matches_actual_single_tenant_actor_rules() {
        let view = build_trace("run-1", &waiting_input_events(), &TraceExtras::default());
        assert!(view.owner.is_none());
        let caveat = view
            .caveats
            .iter()
            .find(|caveat| caveat.contains("owner is unknown"))
            .expect("ownerless caveat");
        assert!(caveat.contains("single-tenant"));
        assert!(!caveat.contains("reject untrusted"));
        // The action gateway accepts the default actor for ownerless traces,
        // which is what the caveat now describes.
        let mut log = TraceActionLog::new();
        let action = &view.pending_actions[0];
        let result = log
            .submit(
                &view,
                Some("http-client"),
                TraceActionRequest::new(
                    &action.action_id,
                    view.version,
                    "req-ownerless",
                    ActionChannel::Api,
                )
                .with_value("scope B"),
            )
            .unwrap();
        assert_eq!(result.status, TraceActionStatus::Accepted);
    }
}
