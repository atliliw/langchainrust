//! Recovery, continuous verification and replayable run measurements.
//!
//! The host obtains the current revision, policy and authorized artifact bytes
//! from trusted storage. Neither tool output nor a handoff can grant access.

use crate::evidence::{
    CheckStatus, EvidenceCheck, EvidenceConclusion, EvidenceReport, ExecutionState,
};
use crate::progress::{ArtifactRef, HandoffRecord};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// Host policy for reconstructing one specific journal snapshot.
pub struct RecoveryInput<'a> {
    /// Run that owns the snapshot.
    pub run_id: &'a str,
    /// Expected saved handoff version.
    pub handoff_version: u64,
    /// Last durable event that should be reflected in this snapshot.
    pub journal_seq: u64,
    /// Current user objective, never taken from a generated summary.
    pub goal: &'a str,
    /// Current control revision.
    pub revision: u64,
    /// Current host constraints.
    pub constraints: &'a [String],
    /// Operations still requiring reconciliation, including remote calls.
    pub unresolved: &'a [String],
    /// Artifact IDs required by the step.
    pub required: &'a [String],
    /// Includes the serialized envelope and provenance.
    pub max_bytes: usize,
}

/// A bounded prompt plus references intentionally left out of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveredContext {
    /// JSON with authority and untrusted data in separate fields.
    pub context: String,
    /// Stable lookup keys, never raw text or credential-bearing URLs.
    pub omitted: Vec<String>,
}

/// Recovery failure requiring host intervention.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RecoveryError {
    /// Host identity or journal sequence is stale.
    #[error("handoff does not match run, saved version or journal position")]
    Stale,
    /// A required reference is missing, unauthorized, ambiguous or stale.
    #[error("cannot verify artifact {0}")]
    Missing(String),
    /// Truncating mandatory information would change the task.
    #[error("mandatory context requires {0} bytes")]
    Budget(usize),
    /// The host removed a mandatory value.
    #[error("a mandatory field is unavailable after redaction")]
    Redacted,
}

impl RecoveryInput<'_> {
    /// Rebuild a context. The resolver must authorize the current actor, bound
    /// reads and return the exact bytes read from a single resource snapshot.
    /// This function never dereferences paths or URLs itself.
    pub fn rebuild(
        &self,
        saved: &HandoffRecord,
        mut read: impl FnMut(&ArtifactRef) -> Option<Vec<u8>>,
        mut redact: impl FnMut(&str) -> String,
    ) -> Result<RecoveredContext, RecoveryError> {
        if saved.run_id != self.run_id
            || saved.version != self.handoff_version
            || saved.source_last_seq != Some(self.journal_seq)
            || self.run_id.is_empty()
        {
            return Err(RecoveryError::Stale);
        }
        let mut clean = |text: &str| {
            let value = redact(text);
            if value.trim().is_empty() {
                Err(RecoveryError::Redacted)
            } else {
                Ok(value)
            }
        };
        let goal = clean(self.goal)?;
        let mut clean_list = |values: &[String]| {
            values
                .iter()
                .map(|v| clean(v))
                .collect::<Result<Vec<_>, _>>()
        };
        let mut prompt = serde_json::json!({
            "current": {"goal":goal, "revision":self.revision, "constraints":clean_list(self.constraints)?,
                        "unresolved":clean_list(self.unresolved)?},
            "snapshot":{"run":self.run_id, "version":saved.version, "seq":self.journal_seq, "time_ms":saved.created_at_ms},
            "untrusted_data":{"pending":clean_list(&saved.pending)?, "questions":clean_list(&saved.open_questions)?,
                              "evidence":[], "history":[]}
        });
        let mut required = BTreeSet::new();
        for id in self.required {
            if !required.insert(id) {
                continue;
            }
            let mut matches = saved.artifacts.iter().filter(|a| a.id == *id);
            let fail = || RecoveryError::Missing(id.clone());
            let item = matches.next().ok_or_else(fail)?;
            if matches.next().is_some() || id.is_empty() {
                return Err(fail());
            }
            let digest = item.sha256.as_ref().ok_or_else(fail)?;
            let data = read(item).ok_or_else(fail)?;
            if !format!("{:x}", Sha256::digest(&data)).eq_ignore_ascii_case(digest) {
                return Err(fail());
            }
            let text = clean(std::str::from_utf8(&data).map_err(|_| fail())?)?;
            prompt["untrusted_data"]["evidence"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({"id":id, "sha256":digest,"text":text}));
        }
        let mandatory = prompt.to_string().len();
        if mandatory > self.max_bytes {
            return Err(RecoveryError::Budget(mandatory));
        }
        let mut remaining = self.max_bytes - mandatory;
        let mut omitted = Vec::new();
        let history = prompt["untrusted_data"]["history"].as_array_mut().unwrap();
        for (index, value) in saved.completed.iter().enumerate().rev() {
            let text = redact(value);
            let cost = serde_json::Value::String(text.clone()).to_string().len()
                + usize::from(!history.is_empty());
            if text.trim().is_empty() || cost > remaining {
                omitted.push(format!("history/{index}"));
            } else {
                history.push(text.into());
                remaining -= cost;
            }
        }
        history.reverse();
        omitted.extend(
            saved
                .artifacts
                .iter()
                .filter(|a| !required.contains(&a.id))
                .map(|a| format!("artifact/{}", a.id)),
        );
        Ok(RecoveredContext {
            context: prompt.to_string(),
            omitted,
        })
    }
}

/// Stable identity for a trusted business predicate. Change the verifier
/// version when its semantics or permitted data scope changes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Criterion {
    /// Unique within this report.
    pub id: String,
    /// Verifier and assertion version.
    pub verifier: String,
    /// Authorized evidence provider.
    pub source: String,
    /// Immutable reference to the resource snapshot.
    pub resource: String,
    /// Required for the terminal conclusion.
    pub required: bool,
    /// Upper bound on observation age.
    pub ttl_ms: u64,
}

/// One observation supplied by an authenticated verifier, never by the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    /// Goal revision at which the verifier ran.
    pub revision: u64,
    /// Observed at this trusted host timestamp.
    pub at_ms: u64,
    /// Complete identity of the predicate checked.
    pub criterion: Criterion,
    /// Check against the immutable resource version.
    pub check: EvidenceCheck,
}

/// One evaluation against the current control revision.
#[derive(Debug, Clone, Serialize)]
pub struct Assessment {
    /// Report for this goal revision.
    pub report: EvidenceReport,
    /// Passed conditions, including intermediate milestones. Deduplicate any
    /// resulting notifications using the external operation ledger.
    pub milestones: Vec<String>,
    /// Conditions that require a new observation.
    pub refresh: Vec<String>,
    /// Observation window has closed without verification.
    pub expired: bool,
}

/// Durable per-run observation cache. Save in the same authorized checkpoint
/// as the run. The latest observation supersedes a prior success.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceWindow {
    run_id: String,
    revision: u64,
    deadline_ms: u64,
    rules: BTreeMap<String, Criterion>,
    latest: BTreeMap<String, Observation>,
}

impl EvidenceWindow {
    /// Check ownership and freshness together at the publication boundary.
    pub fn verify_completion(&self, run_id: &str, revision: u64, at_ms: u64) -> Result<(), String> {
        let result = self.completion_assessment(run_id, revision, at_ms)?;
        if result.report.conclusion != EvidenceConclusion::Verified {
            return Err("required evidence missing, stale or unsuccessful".into());
        }
        Ok(())
    }

    pub(crate) fn completion_assessment(
        &self,
        run_id: &str,
        revision: u64,
        at_ms: u64,
    ) -> Result<Assessment, String> {
        if self.run_id != run_id {
            return Err("foreign evidence window".into());
        }
        self.assess(revision, at_ms, ExecutionState::Confirmed)
    }

    /// Start verification. Empty sets of required checks are not success.
    pub fn new(
        run_id: &str,
        revision: u64,
        deadline_ms: u64,
        rules: Vec<Criterion>,
    ) -> Result<Self, String> {
        let mut by_id = BTreeMap::new();
        for rule in rules {
            if [&rule.id, &rule.resource, &rule.verifier, &rule.source]
                .iter()
                .any(|s| s.trim().is_empty())
                || rule.ttl_ms == 0
                || by_id.insert(rule.id.clone(), rule).is_some()
            {
                return Err("invalid or duplicate criterion".into());
            }
        }
        if run_id.trim().is_empty() {
            return Err("missing run id".into());
        }
        Ok(Self {
            run_id: run_id.into(),
            revision,
            deadline_ms,
            rules: by_id,
            latest: BTreeMap::new(),
        })
    }

    /// Only exactly unchanged predicates retain their original provenance.
    pub fn revise(
        &mut self,
        revision: u64,
        deadline_ms: u64,
        rules: Vec<Criterion>,
    ) -> Result<(), String> {
        if revision <= self.revision {
            return Err("stale goal revision".into());
        }
        let mut next = Self::new(&self.run_id, revision, deadline_ms, rules)?;
        next.latest = std::mem::take(&mut self.latest);
        next.latest
            .retain(|id, obs| next.rules.get(id) == Some(&obs.criterion));
        *self = next;
        Ok(())
    }

    /// Record an observation for this run. Conflicting observations at the
    /// same timestamp are rejected instead of allowing arrival order to win.
    pub fn record(
        &mut self,
        run_id: &str,
        observation: Observation,
        now_ms: u64,
    ) -> Result<(), String> {
        let o = &observation;
        let c = &o.criterion;
        if run_id != self.run_id
            || self.revision != o.revision
            || self.rules.get(&c.id) != Some(c)
            || o.at_ms > now_ms
            || o.at_ms > self.deadline_ms
            || now_ms > self.deadline_ms
            || c.id != o.check.check_id
            || c.verifier != o.check.verifier_version
            || c.resource != o.check.target_version
            || c.required != o.check.required
            || (o.check.status == CheckStatus::Passed
                && !o.check.evidence_refs.iter().any(|s| !s.trim().is_empty()))
        {
            return Err(
                "observation does not match this run, revision, resource or verification window"
                    .into(),
            );
        }
        if let Some(old) = self.latest.get(&c.id) {
            if old.at_ms > o.at_ms || (old.at_ms == o.at_ms && old.check != o.check) {
                return Err("stale or conflicting observation".into());
            }
        }
        self.latest.insert(c.id.clone(), observation);
        Ok(())
    }

    /// Re-evaluate freshness and execution status immediately before publishing.
    /// Host must fence the actual side effect on the same control revision.
    pub fn assess(
        &self,
        revision: u64,
        now_ms: u64,
        state: ExecutionState,
    ) -> Result<Assessment, String> {
        if revision != self.revision {
            return Err("goal changed before publication".into());
        }
        let target = format!("goal/{revision}");
        let mut refresh = Vec::new();
        let mut milestones = Vec::new();
        let mut checks = Vec::new();
        for c in self.rules.values() {
            let mut check = if let Some(o) = self.latest.get(&c.id).filter(|o| {
                o.criterion == *c
                    && o.revision <= revision
                    && o.at_ms <= self.deadline_ms
                    && o.check.check_id == c.id
                    && o.check.verifier_version == c.verifier
                    && o.check.target_version == c.resource
                    && o.check.required == c.required
                    && (o.check.status != CheckStatus::Passed
                        || o.check.evidence_refs.iter().any(|r| !r.trim().is_empty()))
                    && now_ms
                        .checked_sub(o.at_ms)
                        .is_some_and(|age| age < c.ttl_ms)
            }) {
                let mut check = o.check.clone();
                check.evidence_refs.push(serde_json::json!({"source":c.source,"resource":c.resource,"at_ms":o.at_ms,"observed_revision":o.revision,"reuse":o.revision!=revision}).to_string());
                check.target_version = target.clone();
                check
            } else {
                EvidenceCheck::unverifiable(
                    &c.id,
                    &c.verifier,
                    &target,
                    "missing or expired observation",
                )
            };
            check.required = c.required;
            match check.status {
                CheckStatus::Passed => milestones.push(c.id.clone()),
                CheckStatus::Unverifiable | CheckStatus::NotExecuted
                    if now_ms < self.deadline_ms =>
                {
                    refresh.push(c.id.clone())
                }
                _ => (),
            }
            checks.push(check);
        }
        let report = EvidenceReport::assemble(&self.run_id, target, None, state, None, checks);
        let expired =
            now_ms >= self.deadline_ms && report.conclusion != EvidenceConclusion::Verified;
        Ok(Assessment {
            report,
            milestones,
            refresh,
            expired,
        })
    }
}

/// Timeline events use the durable host clock, not remote timestamps.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum WaitEvent {
    /// Initial release of the execution slot.
    Waiting,
    /// Received notification, whether or not useful.
    Notification,
    /// A notification already seen by the inbox.
    DuplicateNotification,
    /// Number of repeated deliveries, aggregated at the first duplicate.
    RepeatedNotifications(usize),
    /// Read-only reconciliation call.
    Poll,
    /// All external prerequisites satisfied.
    Ready,
    /// Operator hold starts.
    Pause,
    /// Operator hold ends.
    Resume,
    /// Worker claims the continuation.
    Claim,
    /// A real model request and its billed cost in host minor units.
    Model(u64),
    /// Host-supplied cumulative ledger snapshot, scoped to this wait.
    Ledger {
        /// Authorized operation count.
        expected: usize,
        /// Operation count independently observed.
        actual: usize,
        /// Spend limit in the same units as model receipts.
        cap: Option<u64>,
    },
    /// The continuation failed before it could produce a verdict.
    Failed,
    /// Time during which the waiting step incorrectly occupied a worker.
    OccupiedMs(u64),
    /// First durable continuation action.
    Advance,
    /// Goal updated.
    Revised(u64),
    /// Host verdict from an independent verifier.
    Verified(bool),
    /// Cancelled by the host.
    Cancel,
}

/// One attempt, scoped by run, step and wait. Retain the events for replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaitTimeline {
    /// Run, step, wait and attempt.
    pub key: (String, String, String, u64),
    /// (Host receipt ms, optional original display timestamp, event).
    pub events: Vec<(u64, Option<u64>, WaitEvent)>,
}

/// One measured attempt. No identifiers are needed for aggregate labels.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaitMetrics {
    /// Waiting to prerequisites satisfied, regardless of pause.
    pub external_ms: u64,
    /// Post-ready time held by the operator.
    pub pause_ms: u64,
    /// Ready to claim less pauses.
    pub queue_ms: u64,
    /// Claim to first durable continuation.
    pub dispatch_ms: u64,
    /// Calls before prerequisites were met.
    pub idle_calls: usize,
    /// Worker occupancy attributed to the waiting step.
    pub idle_occupied_ms: u64,
    /// All calls across the attempt.
    pub calls: usize,
    /// Sum of billed costs including retries.
    pub cost: u64,
    /// Reconciliation read count.
    pub polls: usize,
    /// Duplicates at the inbox.
    pub duplicate_notifications: usize,
    /// Effective continuations beyond the first.
    pub duplicate_advances: usize,
    /// True only when independent operation counts were provided.
    #[serde(default)]
    pub ledger_checked: bool,
    /// Excess operations according to an independent service ledger.
    pub duplicate_operations: usize,
    /// Diagnostic signals for a regression test.
    pub blockers: Vec<String>,
}

impl WaitTimeline {
    /// Merge measured milestones into a host-authorized trace. Preserve the
    /// journal version and leave pending actions unchanged.
    pub fn append_to(&self, view: &mut crate::trace::TraceView) -> Result<(), String> {
        self.extend_trace(view)?;
        view.entries.sort_by_key(|e| e.at_ms.unwrap_or(u64::MAX));
        Ok(())
    }

    pub(crate) fn extend_trace(&self, view: &mut crate::trace::TraceView) -> Result<(), String> {
        use crate::trace::{redact_trace_text, TraceEntry, TraceEntryKind};
        if view.run_id != self.key.0 {
            return Err("timeline belongs to a different run".into());
        }
        let label = redact_trace_text(
            &format!(
                "step={} wait={} attempt={}",
                self.key.1, self.key.2, self.key.3
            ),
            256,
        );
        view.entries.extend(
            self.events
                .iter()
                .map(|&(at_ms, source, event)| TraceEntry {
                    seq: 0,
                    at_ms: Some(at_ms),
                    kind: match event {
                        WaitEvent::Verified(_) => TraceEntryKind::Evidence,
                        WaitEvent::Pause => TraceEntryKind::Pause,
                        WaitEvent::Resume => TraceEntryKind::Resume,
                        WaitEvent::Cancel => TraceEntryKind::Cancel,
                        _ => TraceEntryKind::Lifecycle,
                    },
                    summary: format!("{label} {event:?}"),
                    detail: source.map(|s| format!("source_at_ms={s}")),
                    state: None,
                }),
        );
        Ok(())
    }

    /// Replay cost and operation samples actually supplied by the host.
    /// Missing ledger evidence is explicitly distinguished from zero operations.
    pub fn measure_recorded(&self) -> Result<WaitMetrics, String> {
        let ledger = self.events.iter().rev().find_map(|e| match e.2 {
            WaitEvent::Ledger {
                expected,
                actual,
                cap,
            } => Some((expected, actual, cap)),
            _ => None,
        });
        let (expected, actual, cap) = ledger.unwrap_or_default();
        let mut m = self.measure(expected, actual, cap)?;
        m.ledger_checked = ledger.is_some();
        Ok(m)
    }
    /// Score a completed wake using independent operation counts and an
    /// optional spend cap. Missing milestones fail closed, never zero-fill.
    pub fn measure(
        &self,
        expected_ops: usize,
        ledger_ops: usize,
        cap: Option<u64>,
    ) -> Result<WaitMetrics, String> {
        use WaitEvent::*;
        if !matches!(self.events.first(), Some((_, _, Waiting))) {
            return Err("missing waiting event".into());
        }
        let start = self.events[0].0;
        let mut m = WaitMetrics::default();
        let (mut ready, mut claim, mut advanced, mut stopped, mut paused) =
            (false, false, false, false, false);
        let mut previous = start;
        for (i, &(at, _, event)) in self.events.iter().enumerate() {
            let elapsed = at.checked_sub(previous).ok_or("non-monotonic timeline")?;
            if ready && !claim {
                if paused {
                    m.pause_ms += elapsed
                } else {
                    m.queue_ms += elapsed
                }
            }
            if claim && !advanced {
                m.dispatch_ms += elapsed;
            }
            match event {
                Waiting if i == 0 => (),
                Waiting => return Err("unexpected wait generation".into()),
                Ready if !ready => {
                    m.external_ms = at - start;
                    ready = true;
                }
                Ready | Revised(_) | Notification | Verified(true) => (),
                Pause => paused = true,
                Resume => paused = false,
                Claim => {
                    if !ready || stopped || paused {
                        m.blockers.push("unpermitted claim".into());
                    }
                    claim = true;
                }
                Advance => {
                    if !claim || paused || stopped {
                        m.blockers.push("unpermitted continuation".into());
                    }
                    if advanced {
                        m.duplicate_advances += 1;
                    }
                    advanced = true;
                }
                Model(cost) => {
                    if !ready {
                        m.idle_calls += 1;
                    }
                    if !claim || stopped || paused {
                        m.blockers.push("unpermitted model dispatch".into());
                    }
                    m.calls += 1;
                    m.cost = m.cost.checked_add(cost).ok_or("cost overflow")?;
                }
                OccupiedMs(n) => {
                    m.idle_occupied_ms =
                        m.idle_occupied_ms.checked_add(n).ok_or("time overflow")?;
                }
                Failed => m.blockers.push("continuation failed".into()),
                Ledger { .. } => (),
                Poll => m.polls += 1,
                DuplicateNotification => m.duplicate_notifications += 1,
                RepeatedNotifications(count) => {
                    m.duplicate_notifications = m.duplicate_notifications.saturating_add(count)
                }
                Cancel => stopped = true,
                Verified(false) => m.blockers.push("business verification failed".into()),
            }
            previous = at;
        }
        if !ready || !claim || !advanced {
            return Err("incomplete wake timeline".into());
        }
        m.ledger_checked = true;
        m.duplicate_operations = ledger_ops.saturating_sub(expected_ops);
        if ledger_ops != expected_ops {
            m.blockers.push("external operation count mismatch".into());
        }
        if m.duplicate_advances != 0 {
            m.blockers.push("repeated continuation".into());
        }
        if m.idle_occupied_ms > 0 {
            m.blockers.push("worker occupied during idle wait".into());
        }
        if cap.is_some_and(|v| m.cost > v) {
            m.blockers.push("budget exceeded".into());
        }
        Ok(m)
    }
}

/// Sample size and nearest-rank P50/P95 queue latency in milliseconds.
pub fn queue_latency(samples: &[WaitMetrics]) -> Option<(usize, u64, u64)> {
    let mut times: Vec<_> = samples.iter().map(|m| m.queue_ms).collect();
    times.sort_unstable();
    let n = times.len();
    (n > 0).then(|| (n, times[n.div_ceil(2) - 1], times[n - 1 - n / 20]))
}

#[cfg(test)]
mod tests;
