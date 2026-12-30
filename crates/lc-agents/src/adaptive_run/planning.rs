//! Versioned planning and conflict-aware branch scheduling.
use super::*;
use sha2::{Digest, Sha256};

/// A host-authorized step. Undeclared resource access forces serial execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    /// Stable key in the run.
    pub id: String,
    /// Authorized operation name.
    pub method: String,
    /// Upstream facts this step needs.
    pub dependencies: BTreeSet<String>,
    /// Resource read set.
    pub reads: BTreeSet<String>,
    /// Resource write set.
    pub writes: BTreeSet<String>,
    /// Read-only leaf that may be reported missing on timeout.
    #[serde(default)]
    pub optional: bool,
    /// Explicitly allowed replacements.
    pub alternatives: BTreeSet<String>,
}
impl Step {
    /// A required step with no alternative methods.
    pub fn new(id: &str, method: &str) -> Self {
        Self {
            id: id.into(),
            method: method.into(),
            dependencies: BTreeSet::new(),
            reads: BTreeSet::new(),
            writes: BTreeSet::new(),
            alternatives: BTreeSet::new(),
            optional: false,
        }
    }
    /// Require a predecessor.
    pub fn after(mut self, id: &str) -> Self {
        self.dependencies.insert(id.into());
        self
    }
    /// Declare a read resource.
    pub fn reads(mut self, id: &str) -> Self {
        self.reads.insert(id.into());
        self
    }
    /// Declare a write resource.
    pub fn writes(mut self, id: &str) -> Self {
        self.writes.insert(id.into());
        self
    }
    /// Allow this isolated, read-only leaf to time out without blocking
    /// required work. No other step may depend on an optional artifact.
    pub fn optional(mut self) -> Self {
        self.optional = true;
        self
    }
    /// Grant a method using the same resource bounds.
    pub fn alternative(mut self, method: &str) -> Self {
        self.alternatives.insert(method.into());
        self
    }
    fn direct_conflict(&self, other: &Self) -> bool {
        (self.reads.is_empty() && self.writes.is_empty())
            || (other.reads.is_empty() && other.writes.is_empty())
            || !self.writes.is_disjoint(&other.writes)
            || !self.writes.is_disjoint(&other.reads)
            || !self.reads.is_disjoint(&other.writes)
    }
}

pub(super) fn validate(steps: &BTreeMap<String, Step>) -> Result<()> {
    let mut visited = BTreeSet::new();
    while visited.len() < steps.len() {
        let prev = visited.len();
        for step in steps.values() {
            if step.id.trim().is_empty()
                || step.method.trim().is_empty()
                || step
                    .reads
                    .iter()
                    .chain(&step.writes)
                    .chain(&step.alternatives)
                    .any(|s| s.trim().is_empty())
            {
                return Err(Error::Invalid("empty plan field"));
            }
            if (step.optional && (step.reads.is_empty() || !step.writes.is_empty()))
                || step
                    .dependencies
                    .iter()
                    .any(|id| steps.get(id).is_some_and(|parent| parent.optional))
            {
                return Err(Error::Invalid("optional steps must be read-only leaves"));
            }
            if step.dependencies.is_subset(&visited) {
                visited.insert(step.id.clone());
            }
        }
        if prev == visited.len() {
            return Err(Error::Invalid("cycle or missing dependency"));
        }
    }
    Ok(())
}

/// A classified observation supplied by the host, never inferred from text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Failure {
    /// Timer or rate limit.
    Waiting,
    /// Verified safe to retry.
    SafeTransient,
    /// Possible external side effect.
    UnknownOutcome,
    /// Failed verification or changed source.
    InvalidEvidence,
    /// Insufficient authority or unclear instructions.
    NeedsApproval,
}

/// Durable planner output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Decision {
    /// Wait for the host to resolve a condition.
    Wait,
    /// No external mutation is permitted until reconciliation.
    Reconcile,
    /// Ask the host for a decision.
    Approval,
    /// Bounded safe retry.
    Retry,
    /// Updated only the invalidated subgraph.
    Replanned {
        /// New plan fence.
        revision: Revision,
        /// Invalidated steps.
        affected: BTreeSet<String>,
    },
    /// No progress or exhausted automatic policy.
    Stop,
}

/// A compact evidence audit event.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanChange {
    /// Step ID.
    pub step: String,
    /// Stable evidence fingerprint.
    pub fingerprint: String,
    /// Classification.
    pub failure: Failure,
    /// Original version.
    pub revision: Revision,
    /// Requested method.
    pub proposed: Option<String>,
    /// Resulting action.
    pub action: Decision,
}

/// A single-use, fenced child lease. External operations require their own
/// authorization and idempotency. This lease governs merging the artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Branch {
    /// Authorized step and resource scope.
    pub step: Step,
    /// Parent version.
    pub revision: Revision,
    /// Unique attempt in the parent.
    pub attempt: usize,
    /// Resource versions at issue.
    pub snapshot: BTreeMap<String, u64>,
    /// Parent allocation for this wave. Paid calls must use this lease in Call::branch.
    #[serde(default)]
    pub budget: Option<BranchBudget>,
    tenant: String,
    run: String,
}

impl State {
    fn downstream(&self, id: &str) -> Result<BTreeSet<String>> {
        if !self.steps.contains_key(id) {
            return Err(Error::Invalid("unknown step"));
        }
        let mut set = BTreeSet::from([id.to_owned()]);
        loop {
            let before = set.len();
            for step in self.steps.values() {
                if !step.dependencies.is_disjoint(&set) {
                    set.insert(step.id.clone());
                }
            }
            if set.len() == before {
                return Ok(set);
            }
        }
    }
    fn invalidate(&mut self, affected: &BTreeSet<String>) {
        for id in affected {
            self.missing.remove(id);
            self.approval_inputs.remove(id);
            if self.done.remove(id).is_some()
                && self
                    .steps
                    .get(id)
                    .is_some_and(|step| !step.writes.is_empty())
            {
                self.blocked.insert(id.clone(), Decision::Reconcile);
            }
        }
    }
    // An artifact consumer implicitly reads every source in its snapshot.
    // Both directions matter, regardless of the order in which work is claimed.
    pub(super) fn conflicts(&self, left: &Step, right: &Step) -> bool {
        left.direct_conflict(right)
            || (!left.writes.is_empty()
                && self.snapshot(right).keys().any(|k| left.writes.contains(k)))
            || (!right.writes.is_empty()
                && self.snapshot(left).keys().any(|k| right.writes.contains(k)))
    }
    // Carry forward only leases that are valid under the previous fence.
    // Never resurrect a revoked or outdated attempt via an unrelated edit.
    fn preserve_valid_leases(&mut self) {
        self.extended_leases = self
            .active
            .values()
            .filter(|b| self.check_lease(b).is_ok())
            .map(|b| b.attempt)
            .collect();
    }
    // A prior unresolved mutation fences every consumer of that resource,
    // including indirect readers of artifacts derived from it.
    fn uncertain(&self, step: &Step) -> bool {
        self.blocked.iter().any(|(id, reason)| {
            if *reason != Decision::Reconcile {
                return false;
            }
            self.conflicts(&self.steps[id], step)
        })
    }
    pub(super) fn check_lease(&self, branch: &Branch) -> Result<()> {
        self.check(self.revision)?;
        if self.active.get(&branch.step.id) != Some(branch)
            || (branch.revision != self.revision && !self.extended_leases.contains(&branch.attempt))
            || !self.ready(&branch.step.id)
            || self.snapshot(&branch.step) != branch.snapshot
        {
            return Err(Error::Conflict);
        }
        Ok(())
    }
    pub(super) fn ready(&self, id: &str) -> bool {
        self.steps.get(id).is_some_and(|st| {
            !self.done.contains_key(id)
                && !self.missing.contains(id)
                && !self.blocked.contains_key(id)
                && !self.uncertain(st)
                && st.dependencies.iter().all(|d| self.done.contains_key(d))
        })
    }
    pub(super) fn direct_conflict(&self, step: &Step) -> bool {
        self.ledger.values().any(|r| {
            r.attempt.is_none()
                && r.actual.is_none()
                && (r.step == step.id || self.conflicts(&self.steps[&r.step], step))
        })
    }
    fn wave(&self, slots: usize) -> Result<Vec<Step>> {
        self.check(self.revision)?;
        let limit = slots
            .min(self.limits.concurrency.saturating_sub(self.active.len()))
            .min(self.limits.dispatches.saturating_sub(self.dispatches));
        let mut result = Vec::<Step>::new();
        for step in self.steps.values() {
            if result.len() >= limit {
                break;
            }
            if self.ready(&step.id)
                && !self.active.contains_key(&step.id)
                && !self.direct_conflict(step)
                && !self.active.values().any(|b| self.conflicts(&b.step, step))
                && !result.iter().any(|other| self.conflicts(step, other))
            {
                result.push(step.clone());
            }
        }
        Ok(result)
    }
    pub(super) fn snapshot(&self, step: &Step) -> BTreeMap<String, u64> {
        // A child cannot publish an artifact derived from a stale parent
        // snapshot, even if the parent later produces a new valid artifact.
        let mut pending = vec![step];
        let mut seen = BTreeSet::new();
        let mut result = BTreeMap::new();
        while let Some(current) = pending.pop() {
            if !seen.insert(current.id.clone()) {
                continue;
            }
            for key in current.reads.union(&current.writes) {
                result.insert(
                    key.clone(),
                    self.resources.get(key).copied().unwrap_or_default(),
                );
            }
            pending.extend(
                current
                    .dependencies
                    .iter()
                    .filter_map(|id| self.steps.get(id)),
            );
        }
        result
    }
    fn finish(&mut self, step: &Step, digest: &str) -> Result<bool> {
        if digest.trim().is_empty() || !self.ready(&step.id) {
            return Err(Error::Conflict);
        }
        self.mark_writes(step)?;
        // A write may invalidate its own upstream read. The write still
        // happened, but its receipt does not prove the new inputs valid.
        if !self.ready(&step.id) {
            self.verified_pending
                .insert(step.id.clone(), digest.to_owned());
            self.blocked.insert(step.id.clone(), Decision::Approval);
            return Ok(false);
        }
        self.done.insert(step.id.clone(), digest.to_owned());
        Ok(true)
    }
    // Fence readers immediately, even when the write has not been confirmed.
    // Later reconciliation records an existing effect and must not simulate
    // another write, which could invalidate a sibling's verified receipt.
    fn mark_writes(&mut self, step: &Step) -> Result<()> {
        for key in &step.writes {
            let version = self.resources.entry(key.clone()).or_default();
            *version = version.checked_add(1).ok_or(Error::Conflict)?;
        }
        // Only a newly verified result can inherit the new resource version.
        // A completed write is a receipt, not permission to repeat the action.
        if !step.writes.is_empty() {
            let mut affected = BTreeSet::new();
            for source in self.steps.values() {
                if !source.reads.is_disjoint(&step.writes) {
                    affected.extend(self.downstream(&source.id)?);
                }
            }
            self.invalidate(&affected);
        }
        Ok(())
    }
}

impl AdaptiveRun {
    /// Classify a failure and conditionally substitute one authorized method.
    /// Evidence keys identify verified changes, not timestamps or attempt IDs.
    pub fn replan(
        &self,
        rev: Revision,
        id: &str,
        failure: Failure,
        evidence: &str,
        alternative: Option<&str>,
    ) -> Result<Decision> {
        self.edit(|s| s.decide(rev, id, failure, evidence, alternative, usize::MAX))
    }
}

impl State {
    pub(super) fn decide(
        &mut self,
        rev: Revision,
        id: &str,
        failure: Failure,
        evidence: &str,
        alternative: Option<&str>,
        cap: usize,
    ) -> Result<Decision> {
        let s = self;
        s.check(rev)?;
        let affected = s.downstream(id)?;
        if s.blocked.contains_key(id) || affected.iter().any(|k| s.active.contains_key(k)) {
            return Err(Error::Blocked);
        }
        let step = s.steps.get(id).ok_or(Error::Conflict)?;
        // A confirmed external write stays a fact even if its evidence
        // expires or the business goal changes. Never silently reissue it.
        let failure = if s.done.contains_key(id) && !step.writes.is_empty() {
            Failure::UnknownOutcome
        } else {
            failure
        };
        // A global revision also advances on unrelated plan extensions.
        // Fingerprint actual input facts and their transitive resource versions.
        let inputs: Vec<_> = step
            .dependencies
            .iter()
            .map(|k| (k, s.done.get(k)))
            .collect();
        let fp = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&(
                id,
                failure,
                evidence,
                inputs,
                s.snapshot(step)
            ))?)
        );
        let decision = match failure {
            Failure::UnknownOutcome => Decision::Reconcile,
            Failure::Waiting => Decision::Wait,
            Failure::NeedsApproval => Decision::Approval,
            Failure::SafeTransient
                if s.retries < s.limits.retries
                    && !s.done.contains_key(id)
                    && s.issues.insert(fp.clone()) =>
            {
                s.retries += 1;
                Decision::Retry
            }
            Failure::SafeTransient => Decision::Stop,
            Failure::InvalidEvidence => {
                if s.revision.plan >= s.limits.replans.min(cap) as u64 || s.issues.contains(&fp) {
                    Decision::Stop
                } else if let Some(method) =
                    alternative.filter(|m| *m != step.method && step.alternatives.contains(*m))
                {
                    s.issues.insert(fp.clone());
                    let step = s.steps.get_mut(id).ok_or(Error::Conflict)?;
                    step.method = method.to_owned();
                    // Active downstream steps were ruled out above.
                    s.preserve_valid_leases();
                    s.revision.plan += 1;
                    Decision::Replanned {
                        revision: s.revision,
                        affected: affected.clone(),
                    }
                } else {
                    Decision::Approval
                }
            }
        };
        if decision == Decision::Reconcile && !s.done.contains_key(id) {
            let uncertain = s.steps[id].clone();
            s.mark_writes(&uncertain)?;
        }
        s.invalidate(&affected);
        if decision == Decision::Approval {
            s.approval_inputs
                .insert(id.into(), s.snapshot(&s.steps[id]));
        }
        if !matches!(decision, Decision::Replanned { .. } | Decision::Retry) {
            s.blocked.insert(id.into(), decision.clone());
        }
        s.decisions.push(PlanChange {
            step: id.into(),
            fingerprint: fp,
            failure,
            revision: rev,
            proposed: alternative.map(str::to_owned),
            action: decision.clone(),
        });
        Ok(decision)
    }
}

impl AdaptiveRun {
    /// Claim a specific ready step for isolated execution.
    pub fn claim_step(&self, rev: Revision, id: &str) -> Result<Branch> {
        self.edit(|s| {
            s.check(rev)?;
            if s.active.len() >= s.limits.concurrency || s.dispatches >= s.limits.dispatches {
                return Err(Error::Budget);
            }
            let step = s.steps.get(id).ok_or(Error::Conflict)?.clone();
            if !s.ready(id)
                || s.active.contains_key(id)
                || s.direct_conflict(&step)
                || s.active.values().any(|b| s.conflicts(&b.step, &step))
            {
                return Err(Error::Conflict);
            }
            s.dispatches += 1;
            let branch = Branch {
                budget: None,
                snapshot: s.snapshot(&step),
                step,
                revision: rev,
                attempt: s.dispatches,
                tenant: s.tenant.clone(),
                run: s.run.clone(),
            };
            s.active.insert(id.to_owned(), branch.clone());
            Ok(branch)
        })
    }
    /// Verified external receipts awaiting revalidation of their inputs.
    pub fn pending_receipts(&self) -> Result<BTreeMap<String, String>> {
        self.read(|s| Ok(s.verified_pending.clone()))
    }
    /// Auditable confirmations collected after cancellation, freeze or deadline.
    /// None records confirmed non-execution without granting another attempt.
    pub fn terminal_receipts(&self) -> Result<BTreeMap<String, Option<String>>> {
        self.read(|s| Ok(s.terminal_receipts.clone()))
    }
    /// Reissue a pending approval against rebuilt inputs. Rotate the goal
    /// fence atomically while keeping the step blocked throughout the review.
    /// A response to the previous approval cannot complete this new request.
    pub fn refresh_approval(&self, rev: Revision, id: &str) -> Result<Revision> {
        self.edit(|s| {
            s.check(rev)?;
            let step = s.steps.get(id).ok_or(Error::Conflict)?;
            if s.blocked.get(id) != Some(&Decision::Approval)
                || s.verified_pending.contains_key(id)
                || step.dependencies.iter().any(|k| !s.done.contains_key(k))
                || s.uncertain(step)
                || s.direct_conflict(step)
                || s.active.values().any(|b| s.conflicts(step, &b.step))
            {
                return Err(Error::Conflict);
            }
            s.approval_inputs.insert(id.into(), s.snapshot(step));
            s.preserve_valid_leases();
            s.revision.goal = s.revision.goal.checked_add(1).ok_or(Error::Conflict)?;
            Ok(s.revision)
        })
    }
    /// Resolve a blocked step after external verification. A confirmed write
    /// with stale inputs stays on approval hold. Once prerequisites are rebuilt,
    /// verify the receipt against them and call resolve with its digest again.
    /// None authorizes a fresh attempt only after confirmed non-execution.
    /// For a stale approval use refresh_approval before requesting a new
    /// decision. Never attach a previous response to the refreshed revision.
    pub fn resolve(&self, rev: Revision, id: &str, verified: Option<&str>) -> Result<()> {
        self.edit(|s| {
            if matches!(s.check(rev), Err(Error::Blocked)) {
                if s.blocked.get(id) != Some(&Decision::Reconcile)
                    || verified.is_some_and(|d| d.trim().is_empty())
                    || s.terminal_receipts
                        .get(id)
                        .is_some_and(|old| old.as_deref() != verified)
                {
                    return Err(Error::Blocked);
                }
                // A wall clock correction must not revive a terminal run.
                s.frozen = true;
                s.terminal_receipts
                    .insert(id.into(), verified.map(str::to_owned));
                return Ok(());
            }
            s.check(rev)?;
            let reason = s.blocked.remove(id).ok_or(Error::Conflict)?;
            let approval = s.approval_inputs.remove(id);
            let recorded = s.verified_pending.remove(id);
            if recorded
                .as_deref()
                .is_some_and(|expected| verified != Some(expected))
            {
                return Err(Error::Conflict);
            }
            if let Some(digest) = verified {
                let step = s.steps.get(id).ok_or(Error::Conflict)?.clone();
                if reason == Decision::Approval
                    && recorded.is_none()
                    && approval.as_ref() != Some(&s.snapshot(&step))
                {
                    return Err(Error::Conflict);
                }
                if (reason == Decision::Reconcile || recorded.is_some()) && !step.writes.is_empty()
                {
                    // A host-verified receipt is evidence about a past operation.
                    // It must remain recordable while a sibling is unresolved.
                    if digest.trim().is_empty()
                        || s.active.contains_key(id)
                        || s.done.contains_key(id)
                    {
                        return Err(Error::Conflict);
                    }
                    if step
                        .dependencies
                        .iter()
                        .all(|parent| s.done.contains_key(parent))
                    {
                        s.done.insert(id.into(), digest.into());
                    } else {
                        s.verified_pending.insert(id.into(), digest.into());
                        s.blocked.insert(id.into(), Decision::Approval);
                    }
                } else {
                    if s.direct_conflict(&step)
                        || s.active.values().any(|b| s.conflicts(&step, &b.step))
                    {
                        return Err(Error::Conflict);
                    }
                    s.finish(&step, digest)?;
                }
            }
            s.preserve_valid_leases();
            s.revision.goal = s.revision.goal.checked_add(1).ok_or(Error::Conflict)?;
            Ok(())
        })
    }
    /// Apply an authenticated goal revision, invalidating affected results.
    /// Running branches become stale and must be reconciled explicitly.
    pub fn revise(&self, rev: Revision, invalidated: &[&str]) -> Result<Revision> {
        self.edit(|s| {
            s.check(rev)?;
            for id in invalidated {
                let affected = s.downstream(id)?;
                s.invalidate(&affected);
            }
            s.extended_leases.clear();
            s.revision.goal = s.revision.goal.checked_add(1).ok_or(Error::Conflict)?;
            Ok(s.revision)
        })
    }
    /// Append host-authorized child steps atomically. Only dependencies of
    /// newly added steps can change. Existing checks cannot be removed.
    pub fn extend(&self, rev: Revision, children: Vec<Step>) -> Result<Revision> {
        self.edit(|s| {
            s.check(rev)?;
            if children.is_empty() || s.steps.len().saturating_add(children.len()) > s.limits.steps
            {
                return Err(Error::Budget);
            }
            for step in children {
                if s.steps.insert(step.id.clone(), step).is_some() {
                    return Err(Error::Conflict);
                }
            }
            validate(&s.steps)?;
            // A pure append cannot change existing scopes. Carry only leases
            // already valid before the append, never revive a revoked lease.
            s.preserve_valid_leases();
            s.revision.goal = s.revision.goal.checked_add(1).ok_or(Error::Conflict)?;
            Ok(s.revision)
        })
    }
    /// Inspect completed artifact digests.
    pub fn completed(&self) -> Result<BTreeMap<String, String>> {
        self.read(|s| Ok(s.done.clone()))
    }
    /// Optional steps that timed out. They have no fabricated digest.
    pub fn missing_optional(&self) -> Result<BTreeSet<String>> {
        self.read(|s| Ok(s.missing.clone()))
    }
    /// Inspect planner history.
    pub fn history(&self) -> Result<Vec<PlanChange>> {
        self.read(|s| Ok(s.decisions.clone()))
    }
    /// Preview concurrently eligible work without claiming it.
    pub fn plan_wave(&self, slots: usize) -> Result<Vec<Step>> {
        self.read(|s| s.wave(slots))
    }
    /// Import independently verified local work. Use merge for delegated work.
    pub fn complete(&self, rev: Revision, id: &str, digest: &str) -> Result<()> {
        self.edit(|s| {
            s.check(rev)?;
            let step = s.steps.get(id).ok_or(Error::Conflict)?.clone();
            if s.active.contains_key(id)
                || s.active.values().any(|b| s.conflicts(&b.step, &step))
                || s.direct_conflict(&step)
                || s.direct_inputs.get(id).is_some_and(|(version, snapshot)| {
                    *version != rev || *snapshot != s.snapshot(&step)
                })
            {
                return Err(Error::Conflict);
            }
            s.finish(&step, digest).map(|_| ())
        })
    }
    /// Atomically claim disjoint ready steps. No waiting parent worker is needed.
    pub fn claim_wave(&self, rev: Revision, slots: usize) -> Result<Vec<Branch>> {
        self.claim_allocated_wave(rev, slots, None)
    }
    pub(super) fn claim_allocated_wave(
        &self,
        rev: Revision,
        slots: usize,
        wave_cap: Option<u64>,
    ) -> Result<Vec<Branch>> {
        self.edit(|s| {
            s.check(rev)?;
            let mut leases = Vec::new();
            let mut steps = s.wave(slots)?;
            let allocation = if let Some(cap) = wave_cap {
                let remaining = s.remaining(None)?;
                if cap != 0 && !steps.is_empty() {
                    if remaining.tokens == 0 {
                        return Err(Error::Budget);
                    }
                    steps.truncate(usize::try_from(remaining.tokens).unwrap_or(usize::MAX));
                }
                Some((remaining, cap))
            } else {
                None
            };
            let width = steps.len();
            for (index, step) in steps.into_iter().enumerate() {
                // Give indivisible remainders to the first branches in stable order.
                let budget = allocation.map(|(pool, cap)| {
                    let share =
                        |n: u64| n / width as u64 + u64::from((index as u64) < n % width as u64);
                    BranchBudget {
                        tokens: share(pool.tokens).min(cap),
                        cost: share(pool.cost),
                        calls: pool.calls / width + usize::from(index < pool.calls % width),
                    }
                });
                s.dispatches += 1;
                let branch = Branch {
                    budget,
                    snapshot: s.snapshot(&step),
                    step,
                    revision: rev,
                    attempt: s.dispatches,
                    tenant: s.tenant.clone(),
                    run: s.run.clone(),
                };
                s.active.insert(branch.step.id.clone(), branch.clone());
                leases.push(branch);
            }
            Ok(leases)
        })
    }
    /// Retrieve in-flight leases after restart for reconciliation, not resubmission.
    pub fn pending(&self) -> Result<Vec<Branch>> {
        self.read(|s| Ok(s.active.values().cloned().collect()))
    }
    /// Record an external change and invalidate prior artifacts that read it.
    /// An invalidated step with a possible write needs human reconciliation
    /// before another attempt. Running leases retain their original resource snapshots.
    pub fn resource_changed(&self, key: &str) -> Result<()> {
        self.edit(|s| {
            let version = s.resources.entry(key.into()).or_default();
            *version = version.checked_add(1).ok_or(Error::Conflict)?;
            let mut affected = BTreeSet::new();
            for step in s.steps.values() {
                if step.reads.contains(key) || step.writes.contains(key) {
                    affected.extend(s.downstream(&step.id)?);
                }
            }
            s.invalidate(&affected);
            Ok(())
        })
    }
    /// Accept an isolated artifact only once and only on its original snapshot.
    /// A confirmed write that invalidates its own prerequisite is retained
    /// in pending_receipts until reverified, never automatically repeated.
    pub fn merge(&self, branch: &Branch, digest: &str) -> Result<()> {
        self.merge_outcome(branch, digest).map(|_| ())
    }
    pub(super) fn merge_outcome(&self, branch: &Branch, digest: &str) -> Result<bool> {
        self.edit(|s| {
            s.check_lease(branch)?;
            s.extended_leases.remove(&branch.attempt);
            s.active.remove(&branch.step.id);
            s.finish(&branch.step, digest)
        })
    }
    /// Release a lease after determining its true outcome. Unknown external
    /// outcomes block further work on that step until resolve is called.
    pub fn release(&self, branch: &Branch, unknown: bool) -> Result<()> {
        self.edit(|s| {
            if s.active.get(&branch.step.id) != Some(branch) {
                return Err(Error::Conflict);
            }
            s.active.remove(&branch.step.id);
            s.extended_leases.remove(&branch.attempt);
            if unknown {
                s.mark_writes(&branch.step)?;
                s.blocked
                    .insert(branch.step.id.clone(), Decision::Reconcile);
            }
            Ok(())
        })
    }
}
