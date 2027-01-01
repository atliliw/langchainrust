//! Opt-in dispatch through existing chat models and host-controlled workers.
use super::*;
use crate::subagent::SubagentConfig;
use lc_core::language_models::{BaseChatModel, LLMResult};
use lc_providers::ProviderError;
use std::future::Future;

/// Endpoint bindings must refer to concrete providers which enforce the
/// supplied maximum output and have no independent retry or fallback.
pub type Endpoints = BTreeMap<String, Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>>;

/// A child's report. Child implementations must not mutate shared state.
/// Propose isolated artifacts and perform external commits via host policy.
pub enum Report {
    /// Isolated output for validation and merge.
    Artifact {
        /// Digest of the independently verified artifact.
        digest: String,
        /// Number of observed tool calls.
        tool_calls: usize,
        /// Total observed tokens.
        tokens: usize,
        /// Whether the host verified workspace isolation.
        isolated: bool,
    },
    /// No external effects occurred.
    Failed,
    /// External result cannot be determined.
    Unknown,
}

/// Outcome of one child after a parallel wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BranchResult {
    /// Artifact accepted.
    Merged,
    /// Optional read-only work timed out. No artifact was produced.
    Missing,
    /// Safe to retry only within remaining budget.
    Failed,
    /// Uncertain effect or interrupted invocation.
    Reconcile,
    /// Policy or resource revision changed, or result limits exceeded.
    Rejected,
}

enum WaveReport {
    Complete(Report),
    Revoked,
}

impl AdaptiveRun {
    /// Wait for a branch to lose its authority to dispatch or publish.
    ///
    /// This observes revisions in the shared ledger. A host that stops a
    /// worker in response must still reconcile already-issued writes.
    async fn wait_for_branch_invalidation(&self, branch: &Branch) -> Error {
        let branch = branch.clone();
        self.wait_for_invalidation(move |s| s.check_lease(&branch))
            .await
    }

    // Check the same authority used at dispatch, including durable revisions,
    // invalidated resources, freezes and deadlines. A worker may never wake
    // on its own, so checking only when a result arrives is insufficient.
    async fn wait_for_invalidation(
        &self,
        check: impl Fn(&State) -> Result<()> + Send + Sync + 'static,
    ) -> Error {
        let check = Arc::new(check);
        loop {
            let status = if matches!(self.backend.as_ref(), Backend::Memory(_)) {
                self.read(check.as_ref())
            } else {
                let handle = self.clone();
                let check = check.clone();
                match tokio::task::spawn_blocking(move || handle.read(check.as_ref())).await {
                    Ok(status) => status,
                    Err(_) => return Error::Unconfirmed,
                }
            };
            if let Err(err) = status {
                return err;
            }
            tokio::select! {
                _ = self.cancellation.cancelled() => return Error::Blocked,
                _ = tokio::time::sleep(std::time::Duration::from_millis(50)) => {}
            }
        }
    }

    /// Route and invoke a chat model. A present verifier must check live
    /// permissions and source versions, including revocations. An ambiguous
    /// provider response retains the reservation. Input bounds must include
    /// the per-message framing used by this provider. Never wrap a fallback
    /// chain as one endpoint, as retries need their own admission checks.
    pub async fn chat(
        &self,
        revision: Revision,
        call: &Call,
        endpoints: &Endpoints,
        verify: impl FnOnce(&Route) -> bool,
    ) -> Result<LLMResult> {
        let mut request = call.clone();
        request.models.retain(|m| endpoints.contains_key(&m.id));
        let limit = usize::try_from(call.output).map_err(|_| Error::Budget)?;
        let route = self.reserve(revision, &request)?;
        let metadata = request
            .models
            .iter()
            .find(|m| m.id == route.model)
            .cloned()
            .ok_or(Error::NoModel)?;
        let model = &endpoints[&route.model];
        let config = lc_core::RunnableConfig::new().with_max_tokens(limit);
        if !verify(&route) {
            self.settle(&call.id, Usage::default())?;
            return Err(Error::Blocked);
        }
        let messages = route
            .input
            .into_iter()
            .enumerate()
            .map(|(index, text)| {
                if index < route.system_prefix {
                    lc_schema::Message::system(text)
                } else {
                    lc_schema::Message::human(text)
                }
            })
            .collect();
        if let Err(err) = self.edit(|s| {
            s.check_call_revision(revision, call)?;
            s.validate_call(call)?;
            if s.limits.deadline_ms.is_some_and(|ms| {
                metadata.latency_ms
                    > ms.saturating_sub(chrono::Utc::now().timestamp_millis() as u64)
            }) {
                return Err(Error::Blocked);
            }
            if s.ledger
                .values()
                .any(|r| r.step == call.step && r.dispatched && r.actual.is_none())
            {
                return Err(Error::Unconfirmed);
            }
            let receipt = s.ledger.get_mut(&call.id).ok_or(Error::Conflict)?;
            if receipt.actual.is_some() {
                return Err(Error::Conflict);
            }
            receipt.dispatched = true;
            receipt.admitted_ms = Some(chrono::Utc::now().timestamp_millis());
            if !s.ready(&call.step) {
                return Err(Error::Conflict);
            }
            Ok(())
        }) {
            self.settle(&call.id, Usage::default())?;
            return Err(err);
        }
        let result = tokio::select! {
            biased;
            answer = model.chat(messages, Some(config)) => answer.map_err(|_| Error::Unconfirmed)?,
            _ = self.wait_for_invalidation(move |s| {
                s.check_call_revision(revision, &request)?;
                s.validate_call(&request)
            }) => return Err(Error::Unconfirmed),
        };
        if let Some(usage) = &result.token_usage {
            let tokens = usage
                .total_tokens
                .max(usage.prompt_tokens.saturating_add(usage.completion_tokens))
                as u64;
            if tokens != 0 {
                self.settle(&call.id, metadata.price(tokens).ok_or(Error::Budget)?)?;
            }
        }
        self.read(|s| {
            s.check_call_revision(revision, call)?;
            s.validate_call(call)
        })?;
        Ok(result)
    }

    /// Run a wave with bounded parallelism and deterministic artifact merge
    /// order. Do not hold a parent scheduler lease while awaiting this future.
    /// A dropped wave leaves inspectable pending leases instead of reissuing
    /// unconfirmed work. The factory must enforce the child's real authority
    /// and workspace limits before it performs any external action.
    pub async fn execute_wave<F, Fut>(
        &self,
        rev: Revision,
        slots: usize,
        depth: usize,
        policy: &SubagentConfig,
        worker: F,
    ) -> Result<BTreeMap<String, BranchResult>>
    where
        F: Fn(Branch) -> Fut,
        Fut: Future<Output = Report>,
    {
        if depth >= policy.max_depth
            || policy
                .cancellation
                .as_ref()
                .is_some_and(|c| c.is_cancelled())
        {
            return Err(Error::Blocked);
        }
        let run_deadline = self.read(|s| Ok(s.limits.deadline_ms))?;
        let branches = self.claim_allocated_wave(
            rev,
            slots,
            Some(policy.max_tokens.map_or(u64::MAX, |n| n as u64)),
        )?;
        let tasks = branches.iter().map(|branch| {
            let worker = &worker;
            async move {
                if self.check_branch(branch).is_err() {
                    return Some(WaveReport::Complete(Report::Failed));
                }
                let task = async {
                    let host_cancel = async {
                        if let Some(token) = &policy.cancellation {
                            token.cancelled().await
                        } else {
                            std::future::pending::<()>().await
                        }
                    };
                    tokio::select! {
                        biased;
                        _ = host_cancel => WaveReport::Complete(Report::Unknown),
                        reason = self.wait_for_branch_invalidation(branch) => {
                            if matches!(reason, Error::Conflict) {
                                WaveReport::Revoked
                            } else {
                                WaveReport::Complete(Report::Unknown)
                            }
                        },
                        report = async { worker(branch.clone()).await } => WaveReport::Complete(report),
                    }
                };
                let remaining = run_deadline.map(|ms| {
                    std::time::Duration::from_millis(
                        ms.saturating_sub(chrono::Utc::now().timestamp_millis() as u64),
                    )
                });
                if let Some(deadline) = policy.deadline.into_iter().chain(remaining).min() {
                    tokio::time::timeout(deadline, task).await.ok()
                } else {
                    Some(task.await)
                }
            }
        });
        use futures_util::stream::{FuturesOrdered, StreamExt};
        // Persist each ordered prefix immediately so an unrelated slow child
        // does not hold all earlier artifacts hostage across a crash.
        let mut reports = tasks.collect::<FuturesOrdered<_>>();
        let mut results = BTreeMap::new();
        for branch in &branches {
            let report = match reports.next().await.ok_or(Error::Conflict)? {
                Some(WaveReport::Complete(report)) => Some(report),
                Some(WaveReport::Revoked) => {
                    results.insert(branch.step.id.clone(), self.reject_artifact(branch, None)?);
                    continue;
                }
                None => None,
            };
            if let Some(Report::Artifact { tokens, .. }) = &report {
                // Persist measured work even for rejected or cancelled artifacts.
                // A report contains all branch tokens, including nested chat calls.
                self.edit(|s| {
                    if s.active.get(&branch.step.id) != Some(branch) {
                        return Err(Error::Conflict);
                    }
                    s.reported_tokens.insert(branch.attempt, *tokens as u64);
                    if branch.budget.is_some_and(|cap| *tokens as u64 > cap.tokens) {
                        s.frozen = true;
                    }
                    Ok(())
                })?;
            }
            // The worker may have timed out or failed after submitting a child.
            // Even an optional branch must reconcile before it can be skipped.
            if self.read(|s| Ok(s.pending_child(branch)))? {
                let digest = match &report {
                    Some(Report::Artifact { digest, .. }) => Some(digest.as_str()),
                    _ => None,
                };
                self.release_with_proposal(branch, true, digest)?;
                results.insert(branch.step.id.clone(), BranchResult::Reconcile);
                continue;
            }
            if report.is_none() && branch.step.optional {
                let missing = self.edit(|s| {
                    s.check_lease(branch)?;
                    s.active.remove(&branch.step.id);
                    s.extended_leases.remove(&branch.attempt);
                    s.missing.insert(branch.step.id.clone());
                    Ok(())
                });
                let result = match missing {
                    Ok(()) => BranchResult::Missing,
                    Err(Error::Conflict | Error::Blocked) => {
                        self.release(branch, false)?;
                        BranchResult::Rejected
                    }
                    Err(e) => return Err(e),
                };
                results.insert(branch.step.id.clone(), result);
                continue;
            }
            let result = match report.unwrap_or(Report::Unknown) {
                Report::Artifact {
                    digest,
                    tokens,
                    tool_calls,
                    isolated,
                } if (!policy.require_isolated_workspace || isolated)
                    && !policy
                        .cancellation
                        .as_ref()
                        .is_some_and(|c| c.is_cancelled())
                    && policy.max_tokens.is_none_or(|n| tokens <= n)
                    && policy.max_tool_calls.is_none_or(|n| tool_calls <= n) =>
                {
                    match self.merge_outcome(branch, &digest) {
                        Ok(true) => BranchResult::Merged,
                        Ok(false) => BranchResult::Reconcile,
                        Err(Error::Conflict | Error::Blocked) => {
                            self.reject_artifact(branch, Some(&digest))?
                        }
                        Err(err) => return Err(err),
                    }
                }
                Report::Artifact { digest, .. } => self.reject_artifact(branch, Some(&digest))?,
                Report::Unknown => {
                    self.release(branch, true)?;
                    BranchResult::Reconcile
                }
                Report::Failed => {
                    self.release(branch, false)?;
                    BranchResult::Failed
                }
            };
            results.insert(branch.step.id.clone(), result);
        }
        Ok(results)
    }
    // Rejecting an artifact does not prove its external effect never occurred.
    fn reject_artifact(&self, branch: &Branch, digest: Option<&str>) -> Result<BranchResult> {
        let possible_write =
            !branch.step.writes.is_empty() || self.read(|s| Ok(s.pending_child(branch)))?;
        self.release_with_proposal(branch, possible_write, digest)?;
        Ok(if possible_write {
            BranchResult::Reconcile
        } else {
            BranchResult::Rejected
        })
    }
    /// Recheck the complete lease and snapshot immediately before a branch action.
    pub fn check_branch(&self, branch: &Branch) -> Result<()> {
        self.read(|s| s.check_lease(branch))
    }
}

/// A verified plan-execute observation. Only host validation may mark a step done.
pub enum Assessment {
    /// Verified artifact digest.
    Verified(String),
    /// Classified failure and optional pre-authorized substitute.
    Issue {
        /// What happened.
        failure: Failure,
        /// Stable evidence key.
        evidence: String,
        /// Candidate replacement method.
        alternative: Option<String>,
    },
}

impl AdaptiveRun {
    // A high-level driver owns the lease and cannot leave it stranded
    // when a resource changes while its worker is running. Never release
    // a replacement attempt or silently retry a possible external effect.
    pub(crate) fn assess_owned(
        &self,
        branch: &Branch,
        assessment: Assessment,
        cap: usize,
    ) -> Result<Option<Decision>> {
        let uncertain = !branch.step.writes.is_empty()
            || matches!(
                &assessment,
                Assessment::Issue {
                    failure: Failure::UnknownOutcome,
                    ..
                }
            );
        let result = self.assess(branch, assessment, cap);
        if matches!(&result, Err(Error::Conflict | Error::Blocked)) {
            match self.release(branch, uncertain) {
                Ok(()) | Err(Error::Conflict) => {}
                Err(err) => return Err(err),
            }
        }
        result
    }

    /// Atomically consume the lease and record a verified outcome. The limit
    /// can only tighten the run's replan policy.
    pub fn assess(
        &self,
        branch: &Branch,
        assessment: Assessment,
        max_replans: usize,
    ) -> Result<Option<Decision>> {
        match assessment {
            Assessment::Verified(digest) => self
                .merge_outcome(branch, &digest)
                .map(|published| (!published).then_some(Decision::Approval)),
            Assessment::Issue {
                failure,
                evidence,
                alternative,
            } => self.edit(|s| {
                let id = &branch.step.id;
                s.check_lease(branch)?;
                s.active.remove(id);
                s.extended_leases.remove(&branch.attempt);
                s.decide(
                    s.revision,
                    id,
                    failure,
                    &evidence,
                    alternative.as_deref(),
                    max_replans,
                )
                .map(Some)
            }),
        }
    }
}

/// Reason a host-driven adaptive pass stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pass {
    /// Every required step has a verified artifact. See missing_optional for omissions.
    Complete,
    /// The indicated action needs a host response or external signal.
    Suspended {
        /// Stable step ID.
        step: String,
        /// Durable reason.
        decision: Decision,
    },
    /// Work is already owned by a concurrent or interrupted worker.
    Pending,
}

impl AdaptiveRun {
    /// Drain independent ready work sequentially. Each invocation runs outside
    /// the state lock. Host-supplied assessments may trigger immediate bounded
    /// retries or replacements. External waits return to the scheduler.
    ///
    /// A worker receiving a branch can use its lease on Call::branch, and must
    /// handle real tool authorization before irreversible actions.
    pub async fn drive<F, Fut>(&self, mut worker: F) -> Result<Pass>
    where
        F: FnMut(Branch) -> Fut,
        Fut: Future<Output = Assessment>,
    {
        self.drive_checked(usize::MAX, |branch| {
            let result = worker(branch);
            async move { Ok(result.await) }
        })
        .await
    }

    pub(crate) async fn drive_checked<F, Fut>(&self, cap: usize, mut worker: F) -> Result<Pass>
    where
        F: FnMut(Branch) -> Fut,
        Fut: Future<Output = Result<Assessment>>,
    {
        loop {
            let revision = self.revision()?;
            let Some(branch) = self.claim_wave(revision, 1)?.pop() else {
                return self.read(|s| {
                    s.check(revision)?;
                    if s.done.len() + s.missing.len() == s.steps.len() {
                        return Ok(Pass::Complete);
                    }
                    if let Some((step, decision)) = s.blocked.iter().next() {
                        return Ok(Pass::Suspended {
                            step: step.clone(),
                            decision: decision.clone(),
                        });
                    }
                    if s.active.is_empty() && !s.ledger.values().any(|r| r.actual.is_none()) {
                        return Err(Error::Budget);
                    }
                    Ok(Pass::Pending)
                });
            };
            if let Err(err) = self.check_branch(&branch) {
                self.release(&branch, false)?;
                return Err(err);
            }
            let observed = tokio::select! {
                biased;
                result = worker(branch.clone()) => result,
                reason = self.wait_for_branch_invalidation(&branch) => {
                    // A superseded read can be discarded. Never infer that
                    // an interrupted write did not reach its destination.
                    if matches!(reason, Error::Conflict) && !branch.step.reads.is_empty()
                        && branch.step.writes.is_empty()
                    {
                        Err(Error::Conflict)
                    } else {
                        Err(Error::Unconfirmed)
                    }
                },
            };
            let assessment = match observed {
                Ok(assessment) => assessment,
                Err(err) => {
                    self.release(&branch, matches!(err, Error::Unconfirmed))?;
                    return Err(err);
                }
            };
            let decision = self.assess_owned(&branch, assessment, cap)?;
            if let Some(action) = decision {
                if !matches!(action, Decision::Retry | Decision::Replanned { .. }) {
                    return Ok(Pass::Suspended {
                        step: branch.step.id,
                        decision: action,
                    });
                }
            }
        }
    }

    /// Escalate only when a completed, read-only response fails a host check.
    /// The supplied call ID is used for the first attempt. Every subsequent
    /// endpoint receives a fresh reservation and all policy filters are reapplied.
    /// Uncertain outcomes do not fall through to another endpoint.
    pub async fn verified_chat(
        &self,
        revision: Revision,
        mut call: Call,
        endpoints: &Endpoints,
        mut authorize: impl FnMut(&Route) -> bool,
        mut accepts: impl FnMut(&LLMResult) -> bool,
    ) -> Result<LLMResult> {
        let base = call.id.clone();
        for index in 0..call.models.len() {
            if index != 0 {
                call.id = format!("{base}/escalation/{index}");
                call.difficult = true;
            }
            let reply = self
                .chat(revision, &call, endpoints, &mut authorize)
                .await?;
            if accepts(&reply) {
                return Ok(reply);
            }
            let receipt = self.reservation(&call.id)?.ok_or(Error::Conflict)?;
            if receipt.actual.is_none() {
                return Err(Error::Unconfirmed);
            }
            call.models.retain(|m| m.id != receipt.model);
        }
        Err(Error::Invalid("all eligible responses failed validation"))
    }
}
