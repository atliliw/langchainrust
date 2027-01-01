//! Durable, bounded parallel plans for a managed worker on a shared local
//! filesystem. Keep the plan directory outside every agent workspace.
use async_trait::async_trait;
use lc_agents::{
    adaptive_run::{
        AdaptiveRun, Branch, BranchResult, Decision, Error, Failure, Limits, ManagedLink,
        PlanProgress, Report, Step as PlanStep,
    },
    SubagentConfig,
};
use lc_runtime::managed::{ManagedTask, Next, Step, Wait};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

/// One leased attempt. Recheck both the parent and branch before every effect.
pub struct PlanBranch {
    /// Current managed control and operation authority.
    pub parent: Step,
    /// Shared budget and resource ledger. Pass the branch to paid model calls.
    pub ledger: AdaptiveRun,
    /// Single-use lease with its resource versions and budget allocation.
    pub branch: Branch,
}

impl PlanBranch {
    /// Check that the parent and branch both still authorize dispatch.
    pub async fn current(&self) -> Result<(), String> {
        if !self.parent.current().await? {
            return Err("plan parent superseded".into());
        }
        self.ledger
            .check_managed_branch(
                &self.branch,
                &self.parent.run_id,
                self.parent.tenant.as_deref().unwrap_or("local"),
                self.parent.generation,
                self.parent.version,
            )
            .map_err(message)
    }
}

/// Implement the authorized steps of a plan. A worker must independently
/// validate artifacts and use the parent operation journal for external writes.
#[async_trait]
pub trait PlanWorker: Send + Sync + 'static {
    /// Dispatch this authorized attempt. Use Unknown for uncertain effects.
    /// On a confirmed terminal child call ledger.finish_child before returning.
    async fn execute(&self, attempt: PlanBranch) -> Report;

    /// Select changed roots from the new effective instructions. The planner
    /// invalidates their consumers automatically. By default invalidate all.
    /// For a trusted change set use [ManagedPlan::affected_by_resources].
    fn affected(&self, _parent: &Step, steps: &[PlanStep]) -> Result<Vec<String>, String> {
        Ok(steps.iter().map(|s| s.id.clone()).collect())
    }

    /// Classify a confirmed side-effect-free failure with a stable evidence
    /// fingerprint and optional pre-authorized substitute method.
    fn failure(&self, _parent: &Step, _id: &str) -> (Failure, String, Option<String>) {
        (Failure::SafeTransient, "worker failed".into(), None)
    }

    /// Reconcile suspended decisions using trusted evidence. An answer is only
    /// a hint. Call ledger.resolve with the actual evidence to unblock work.
    async fn reconcile(&self, _parent: &Step, _ledger: &AdaptiveRun) -> Result<(), String> {
        Ok(())
    }

    /// Observe a superseded child. Only send cancellation if send is true.
    /// Return true only upon confirming the old child has become terminal.
    /// Return false for a pending child. An error during a goal revision
    /// pauses for plan review. A subsequent check must not resend a claimed
    /// cancellation, even when the original response was lost.
    async fn retire(
        &self,
        _run: &str,
        _tenant: Option<&str>,
        _link: &ManagedLink,
        _send: bool,
    ) -> Result<bool, String> {
        Ok(false)
    }
}

/// Executes one parallel wave per managed dispatch. Progress and child
/// cancellation intents survive independent workers reopening the same root.
pub struct ManagedPlan {
    directory: PathBuf,
    definition: String,
    initial: Vec<PlanStep>,
    limits: Limits,
    policy: SubagentConfig,
    worker: Arc<dyn PlanWorker>,
    depth: usize,
}

enum Retirement {
    Complete,
    Pending,
    Review,
}

fn message(e: Error) -> String {
    e.to_string()
}

impl ManagedPlan {
    /// Translate a host-verified resource change set to plan roots. The
    /// ledger invalidates those roots and their transitive dependents.
    /// An unknown resource or missing change set invalidates the whole plan.
    /// Steps with no resource declarations always require revalidation.
    /// Never infer the trusted change set from unverified model output.
    pub fn affected_by_resources(steps: &[PlanStep], changed: &[&str]) -> Vec<String> {
        let all = || steps.iter().map(|step| step.id.clone()).collect::<Vec<_>>();
        let mut roots = std::collections::BTreeSet::new();
        if changed.is_empty() {
            return all();
        }
        for resource in changed {
            let mut known = false;
            for step in steps {
                if step.reads.contains(*resource) || step.writes.contains(*resource) {
                    roots.insert(step.id.as_str());
                    known = true;
                }
            }
            if !known || resource.trim().is_empty() {
                return all();
            }
        }
        steps
            .iter()
            .filter(|step| {
                roots.contains(step.id.as_str())
                    || (step.reads.is_empty() && step.writes.is_empty())
            })
            .map(|step| step.id.clone())
            .collect()
    }

    /// The stable definition must include the worker policy and child profiles.
    /// Use a different trusted directory for each independent service namespace.
    pub fn new(
        root: impl AsRef<Path>,
        definition: impl Into<String>,
        initial: Vec<PlanStep>,
        limits: Limits,
        policy: SubagentConfig,
        worker: impl PlanWorker,
    ) -> Result<Self, String> {
        let definition = definition.into();
        if definition.trim().is_empty() || definition.len() > 256 || policy.max_depth == 0 {
            return Err("invalid plan identity or depth".into());
        }
        AdaptiveRun::memory("validation", "validation", limits.clone(), initial.clone())
            .map_err(message)?;
        let directory = root.as_ref().canonicalize().map_err(|e| e.to_string())?;
        if !directory.is_dir() {
            return Err("plan root must be a directory".into());
        }
        Ok(Self {
            directory,
            definition,
            initial,
            limits,
            policy,
            worker: Arc::new(worker),
            depth: 0,
        })
    }

    /// Set the host-verified nesting depth. A child cannot reset its parent limit.
    pub fn with_depth(mut self, depth: usize) -> Result<Self, String> {
        if depth >= self.policy.max_depth {
            return Err("plan nesting limit exhausted".into());
        }
        self.depth = depth;
        Ok(self)
    }

    fn path(&self, run: &str, tenant: Option<&str>) -> PathBuf {
        let key = json!([self.definition, tenant, run]);
        self.directory
            .join(format!("{:x}", Sha256::digest(key.to_string())))
    }

    /// Open the plan for host-side reconciliation after verifying ownership.
    pub fn ledger(&self, run: &str, tenant: Option<&str>) -> Result<AdaptiveRun, String> {
        AdaptiveRun::open(self.path(run, tenant), tenant.unwrap_or("local"), run).map_err(message)
    }

    fn begin(&self, step: &Step) -> Result<AdaptiveRun, String> {
        let dir = self.path(&step.run_id, step.tenant.as_deref());
        if dir
            .join("state.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return self.ledger(&step.run_id, step.tenant.as_deref());
        }
        if !step.checkpoint.is_null() {
            return Err("missing managed plan ledger".into());
        }
        match AdaptiveRun::create(
            dir,
            step.tenant.as_deref().unwrap_or("local"),
            &step.run_id,
            self.limits.clone(),
            self.initial.clone(),
        ) {
            Err(Error::Conflict) => self.ledger(&step.run_id, step.tenant.as_deref()),
            result => result.map_err(message),
        }
    }

    async fn retire(
        &self,
        ledger: &AdaptiveRun,
        run: &str,
        tenant: Option<&str>,
        cancelled: bool,
    ) -> Result<Retirement, String> {
        let mut state = Retirement::Complete;
        let mut first_error = None;
        let mut links = ledger.children().map_err(message)?;
        // A slow reconciliation may exhaust the parent's cancellation timeout.
        // Prioritize children that have never had a cancellation attempt.
        links.sort_by_key(|link| {
            (
                link.cancelling || link.receipt.is_none(),
                link.branch.attempt,
            )
        });
        for link in links {
            if !cancelled && !link.superseded {
                continue;
            }
            let outcome = async {
                let send = ledger.claim_child_cancel(&link.branch).map_err(message)?;
                match self.worker.retire(run, tenant, &link, send).await {
                    Ok(true) => ledger.finish_child(&link.branch).map_err(message)?,
                    Ok(false) if link.receipt.is_none() => state = Retirement::Review,
                    Ok(false) if matches!(state, Retirement::Complete) => {
                        state = Retirement::Pending
                    }
                    Ok(false) => {}
                    // A lost response must not terminate the parent and strand
                    // its recorded child. Allow an authenticated wake for a
                    // read-only reconciliation. Never checkpoint raw errors.
                    Err(_) if !cancelled => state = Retirement::Review,
                    Err(error) => return Err(error),
                }
                Ok::<_, String>(())
            }
            .await;
            match outcome {
                Ok(()) => {}
                Err(error) => {
                    // Keep the claimed link for read-only reconciliation. An
                    // error at one destination must not strand its siblings.
                    first_error.get_or_insert(error);
                }
            }
        }
        first_error.map_or(Ok(state), Err)
    }

    async fn cancel(&self, run: &str, tenant: Option<&str>) -> Result<String, String> {
        if !self
            .path(run, tenant)
            .join("state.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok("local-only".into());
        }
        let ledger = self.ledger(run, tenant)?;
        ledger.cancel().map_err(message)?;
        if matches!(
            self.retire(&ledger, run, tenant, true).await?,
            Retirement::Complete
        ) {
            Ok("cancelled".into())
        } else {
            Ok("pending".into())
        }
    }

    fn suspension(ledger: &AdaptiveRun, progress: &PlanProgress) -> Result<Option<Next>, String> {
        if progress
            .blocked
            .values()
            .any(|d| matches!(d, Decision::Stop))
        {
            return Err("adaptive retry or replanning limit reached".into());
        }
        let children = ledger.children().map_err(message)?;
        let checkpoint = json!({"plan":progress.revision,"blocked":progress.blocked});
        if !children.is_empty() && children.iter().all(|link| link.receipt.is_some()) {
            return Ok(Some(Next::Wait(Wait::timer(1000, checkpoint))));
        }
        if !progress.outstanding.is_empty()
            || !progress.conflicts.is_empty()
            || !progress.blocked.is_empty()
            || !children.is_empty()
        {
            return Ok(Some(Next::Wait(Wait::question("plan-review", checkpoint))));
        }
        Ok(None)
    }
}

#[async_trait]
impl ManagedTask for ManagedPlan {
    fn dispatch_identity(&self) -> Result<Option<String>, String> {
        let root = self
            .directory
            .to_str()
            .ok_or("plan directory must be valid UTF-8")?;
        let identity = json!([
            "managed-plan/v1",
            self.definition,
            root,
            self.initial,
            self.limits,
            self.depth,
            self.policy.max_depth,
            self.policy.deadline,
            self.policy.max_tokens,
            self.policy.max_tool_calls,
            self.policy.require_isolated_workspace
        ]);
        Ok(Some(format!("{:x}", Sha256::digest(identity.to_string()))))
    }

    async fn cancel_remote(&self, run: &str, tenant: Option<&str>) -> Result<String, String> {
        self.cancel(run, tenant).await
    }

    async fn reconcile_cancel(&self, run: &str, tenant: Option<&str>) -> Result<String, String> {
        self.cancel(run, tenant).await
    }

    async fn step(&self, step: Step) -> Result<Next, String> {
        if !step.current().await? {
            return Err("plan parent superseded".into());
        }
        let ledger = self.begin(&step)?;
        let goal = format!(
            "{:x}",
            Sha256::digest(json!([step.input, step.instructions]).to_string())
        );
        let previous = ledger.managed_goal().map_err(message)?;
        let affected = if !previous.is_empty() && goal != previous {
            self.worker
                .affected(&step, &ledger.plan_steps().map_err(message)?)?
        } else {
            Vec::new()
        };
        ledger
            .bind_managed_attempt(step.generation, step.version, &goal, &affected)
            .map_err(message)?;
        if !step.unresolved_operations().await?.is_empty() {
            return Err("verify outstanding plan operations".into());
        }
        self.worker.reconcile(&step, &ledger).await?;
        if !step.current().await? {
            return Err("plan parent superseded".into());
        }
        match self
            .retire(&ledger, &step.run_id, step.tenant.as_deref(), false)
            .await?
        {
            Retirement::Complete => {}
            Retirement::Pending => {
                return Ok(Next::Wait(Wait::timer(1000, json!({"retiring":true}))))
            }
            Retirement::Review => {
                return Ok(Next::Wait(Wait::question(
                    "plan-review",
                    json!({"retiring":true}),
                )))
            }
        }
        let before = ledger.progress().map_err(message)?;
        if before.complete {
            return Ok(Next::Done(json!(before).to_string()));
        }
        if let Some(next) = Self::suspension(&ledger, &before)? {
            return Ok(next);
        }
        let wave = ledger.execute_wave(
            before.revision,
            self.limits.concurrency,
            self.depth,
            &self.policy,
            |branch| {
                let attempt = PlanBranch {
                    parent: step.clone(),
                    ledger: ledger.clone(),
                    branch,
                };
                async move {
                    if attempt.current().await.is_err() {
                        return Report::Failed;
                    }
                    self.worker.execute(attempt).await
                }
            },
        );
        let results = tokio::select! {
            biased;
            stale=step.wait_until_invalidated()=>{stale?;return Err("plan generation superseded".into());}
            result=wave=>result.map_err(message)?,
        };
        if results.is_empty() {
            return Err("no remaining adaptive dispatch budget or eligible work".into());
        }
        if !step.current().await? {
            return Err("plan parent superseded".into());
        }
        let mut revision = before.revision;
        for (id, result) in results {
            if result == BranchResult::Failed || result == BranchResult::Rejected {
                let (failure, evidence, alternative) = self.worker.failure(&step, &id);
                let decision = ledger
                    .replan(revision, &id, failure, &evidence, alternative.as_deref())
                    .map_err(message)?;
                if let Decision::Replanned {
                    revision: updated, ..
                } = decision
                {
                    revision = updated;
                }
            }
        }
        let progress = ledger.progress().map_err(message)?;
        if progress.revision != revision {
            return Err("adaptive plan changed before publication".into());
        }
        if progress.complete {
            return Ok(Next::Done(json!(progress).to_string()));
        }
        if let Some(next) = Self::suspension(&ledger, &progress)? {
            return Ok(next);
        }
        Ok(Next::Wait(Wait::timer(
            0,
            json!({"plan":progress.revision}),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_runtime::managed::{open, Action, Command};
    use std::sync::Mutex;

    struct Fixture(Arc<Mutex<Vec<String>>>);
    #[async_trait]
    impl PlanWorker for Fixture {
        async fn execute(&self, attempt: PlanBranch) -> Report {
            let name = attempt.branch.step.method.clone();
            self.0.lock().unwrap().push(name.clone());
            if name == "fail" {
                return Report::Failed;
            }
            assert!(attempt.branch.budget.is_some());
            Report::Artifact {
                digest: name,
                tokens: 1,
                tool_calls: 0,
                isolated: true,
            }
        }
        fn failure(&self, _: &Step, _: &str) -> (Failure, String, Option<String>) {
            (
                Failure::InvalidEvidence,
                "test failed".into(),
                Some("repaired".into()),
            )
        }
        fn affected(&self, _: &Step, _: &[PlanStep]) -> Result<Vec<String>, String> {
            Ok(vec!["b".into()])
        }
    }

    #[tokio::test]
    async fn managed_plan_reopens_after_a_parallel_wave_and_replans_only_the_changed_root() {
        let dir = tempfile::tempdir().unwrap();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let plan = || {
            ManagedPlan::new(
                dir.path(),
                "plan-v1",
                vec![
                    PlanStep::new("a", "left").reads("a"),
                    PlanStep::new("b", "fail")
                        .alternative("repaired")
                        .reads("b"),
                    PlanStep::new("c", "join").after("a").after("b"),
                ],
                Limits::default(),
                SubagentConfig::new("worker", "test"),
                Fixture(calls.clone()),
            )
            .unwrap()
        };
        let db = dir.path().join("db");
        let first = open(&db, plan()).unwrap();
        let id = first.submit("task".into()).await.unwrap();
        first.process_one().await.unwrap();
        assert_eq!(
            plan().ledger(&id, None).unwrap().completed().unwrap().len(),
            1
        );
        first.process_one().await.unwrap();
        assert_eq!(
            plan().ledger(&id, None).unwrap().completed().unwrap().len(),
            2
        );
        drop(first);
        let service = open(&db, plan()).unwrap();
        service
            .command(
                &id,
                None,
                Command {
                    id: "change".into(),
                    expected: 0,
                    action: Action::Revise {
                        text: "update b".into(),
                    },
                },
            )
            .await
            .unwrap();
        service.process_one().await.unwrap();
        service.process_one().await.unwrap();
        let progress = plan().ledger(&id, None).unwrap().progress().unwrap();
        assert!(progress.complete);
        assert_eq!(progress.artifacts.len(), 3);
        assert_eq!(
            service.managed_view(&id, None).await.unwrap().status,
            "completed"
        );
        let calls = calls.lock().unwrap();
        assert_eq!(calls.iter().filter(|s| *s == "left").count(), 1);
        assert_eq!(calls.iter().filter(|s| *s == "repaired").count(), 2);
        assert_eq!(calls.iter().filter(|s| *s == "join").count(), 1);
    }

    #[test]
    fn managed_plan_requires_an_exact_choice_for_competing_artifacts() {
        let ledger = AdaptiveRun::memory(
            "tenant",
            "parent",
            Limits::default(),
            vec![
                PlanStep::new("one", "edit").writes("output"),
                PlanStep::new("two", "edit").writes("output"),
            ],
        )
        .unwrap();
        let revision = ledger.bind_managed_attempt(1, 0, "goal", &[]).unwrap();
        ledger.complete(revision, "one", "a").unwrap();
        ledger.complete(revision, "two", "b").unwrap();
        let pending = ledger.progress().unwrap();
        assert!(!pending.complete);
        let proposals = &pending.conflicts["output"];
        assert_eq!(proposals.len(), 2);
        assert!(ledger
            .select_proposal(revision, "output", proposals, "foreign")
            .is_err());
        ledger
            .select_proposal(revision, "output", proposals, "b")
            .unwrap();
        let resolved = ledger.progress().unwrap();
        assert!(resolved.complete);
        assert_eq!(resolved.artifacts.len(), 2);
        assert_eq!(resolved.selected["output"], "b");
    }

    #[tokio::test]
    async fn managed_plan_unfinished_child_blocks_retry_after_worker_failure() {
        let ledger = AdaptiveRun::memory(
            "store",
            "run",
            Limits::default(),
            vec![PlanStep::new("a", "update").reads("order").writes("order")],
        )
        .unwrap();
        let revision = ledger.bind_managed_attempt(1, 0, "goal", &[]).unwrap();
        let results = ledger
            .execute_wave(
                revision,
                1,
                0,
                &SubagentConfig::new("worker", "test"),
                |branch| {
                    let ledger = &ledger;
                    async move {
                        ledger.track_child(&branch, "local").unwrap();
                        ledger
                            .record_child(&branch, json!({"run":"child"}))
                            .unwrap();
                        Report::Failed
                    }
                },
            )
            .await
            .unwrap();
        assert_eq!(results["a"], BranchResult::Reconcile);
        let link = ledger.children().unwrap().pop().unwrap();
        assert!(!link.superseded);
        assert!(ledger.claim_wave(revision, 1).unwrap().is_empty());
        assert!(ledger.resolve(revision, "a", None).is_err());
        ledger.finish_child(&link.branch).unwrap();
        ledger.resolve(revision, "a", Some("confirmed")).unwrap();
        assert!(ledger.progress().unwrap().complete);
    }

    #[test]
    fn managed_plan_revised_resources_preserve_siblings_and_fence_old_acceptance() {
        let steps = vec![
            PlanStep::new("api", "build").reads("service"),
            PlanStep::new("ui", "build").reads("layout"),
            PlanStep::new("preview", "render")
                .reads("browser")
                .after("ui"),
            PlanStep::new("check", "verify")
                .reads("suite")
                .after("preview"),
        ];
        let roots = ManagedPlan::affected_by_resources(&steps, &["layout"]);
        assert_eq!(roots, ["ui"]);
        for incomplete in [&[][..], &["layout", "unknown"][..]] {
            assert_eq!(
                ManagedPlan::affected_by_resources(&steps, incomplete).len(),
                steps.len()
            );
        }
        let ledger = AdaptiveRun::memory("store", "run", Limits::default(), steps).unwrap();
        let v = ledger.bind_managed_attempt(1, 0, "old", &[]).unwrap();
        for key in ["api", "ui", "preview"] {
            ledger.complete(v, key, key).unwrap();
        }
        let old_check = ledger.claim_step(v, "check").unwrap();
        let next = ledger.bind_managed_attempt(2, 1, "new", &roots).unwrap();
        assert!(ledger.merge(&old_check, "stale").is_err());
        let kept = ledger.completed().unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept["api"], "api");
        for key in ["ui", "preview", "check"] {
            ledger.complete(next, key, "new").unwrap();
        }
        assert!(ledger.progress().unwrap().complete);
    }

    #[test]
    fn managed_plan_resource_change_retires_child_and_checks_dispatch_identity() {
        let ledger = AdaptiveRun::memory(
            "store",
            "run",
            Limits::default(),
            vec![PlanStep::new("a", "lookup").reads("order")],
        )
        .unwrap();
        let revision = ledger.bind_managed_attempt(1, 0, "goal", &[]).unwrap();
        let branch = ledger.claim_wave(revision, 1).unwrap().pop().unwrap();
        ledger
            .check_managed_branch(&branch, "run", "store", 1, 0)
            .unwrap();
        for (run, tenant, generation, control) in [
            ("other", "store", 1, 0),
            ("run", "other", 1, 0),
            ("run", "store", 2, 0),
            ("run", "store", 1, 1),
        ] {
            assert!(ledger
                .check_managed_branch(&branch, run, tenant, generation, control)
                .is_err());
        }
        ledger.track_child(&branch, "local").unwrap();
        assert!(ledger.merge(&branch, "premature").is_err());
        ledger.resource_changed("order").unwrap();
        assert!(ledger.children().unwrap()[0].superseded);
        assert!(!ledger.claim_child_cancel(&branch).unwrap());
        ledger
            .record_child(&branch, json!({"run":"child"}))
            .unwrap();
        assert!(ledger.claim_child_cancel(&branch).unwrap());
        assert!(!ledger.claim_child_cancel(&branch).unwrap());
        ledger.finish_child(&branch).unwrap();
        assert!(ledger.merge(&branch, "late").is_err());
    }

    #[tokio::test]
    async fn managed_plan_lost_retirement_reply_survives_revision_and_reopen() {
        struct Child(Arc<Mutex<Vec<bool>>>);
        #[async_trait]
        impl PlanWorker for Child {
            async fn execute(&self, ctx: PlanBranch) -> Report {
                assert_eq!(
                    ctx.parent.version, 0,
                    "unconfirmed child must block replacement"
                );
                ctx.ledger.track_child(&ctx.branch, "dest").unwrap();
                ctx.ledger
                    .record_child(&ctx.branch, json!({"child":"id"}))
                    .unwrap();
                Report::Failed
            }
            async fn retire(
                &self,
                _: &str,
                _: Option<&str>,
                _: &ManagedLink,
                send: bool,
            ) -> Result<bool, String> {
                self.0.lock().unwrap().push(send);
                if send {
                    Err("lost response".into())
                } else {
                    Ok(true)
                }
            }
        }
        let root = tempfile::tempdir().unwrap();
        let calls = Arc::new(Mutex::new(vec![]));
        let plan = || {
            ManagedPlan::new(
                root.path(),
                "plan",
                vec![PlanStep::new("order", "update").writes("order")],
                Limits::default(),
                SubagentConfig::new("worker", "test"),
                Child(calls.clone()),
            )
            .unwrap()
        };
        let db = root.path().join("runs.db");
        let first = open(&db, plan()).unwrap();
        let run = first.submit("task".into()).await.unwrap();
        first.process_one().await.unwrap().unwrap();
        first
            .command(
                &run,
                None,
                Command {
                    id: "revise".into(),
                    expected: 0,
                    action: Action::Revise {
                        text: "change".into(),
                    },
                },
            )
            .await
            .unwrap();
        first.process_one().await.unwrap().unwrap();
        let review = first.managed_view(&run, None).await.unwrap();
        assert!(review.awaiting_answer);
        assert_eq!(review.key.as_deref(), Some("plan-review"));
        drop(first);
        let other = open(&db, plan()).unwrap();
        other
            .command(
                &run,
                None,
                review.answer("check", "plan-review", json!(true)).unwrap(),
            )
            .await
            .unwrap();
        other.process_one().await.unwrap().unwrap();
        let ledger = plan().ledger(&run, None).unwrap();
        assert!(ledger.children().unwrap().is_empty());
        // Confirming cancellation cannot prove the business write was absent.
        assert_eq!(
            ledger.progress().unwrap().blocked["order"],
            Decision::Reconcile
        );
        assert!(
            other
                .managed_view(&run, None)
                .await
                .unwrap()
                .awaiting_answer
        );
        assert_eq!(*calls.lock().unwrap(), vec![true, false]);
    }

    #[tokio::test]
    async fn managed_plan_cancellation_isolates_sibling_errors_across_restart() {
        struct Retire(Arc<Mutex<Vec<(usize, bool)>>>);
        #[async_trait]
        impl PlanWorker for Retire {
            async fn execute(&self, _: PlanBranch) -> Report {
                panic!("cancellation must never dispatch a branch");
            }
            async fn retire(
                &self,
                _: &str,
                _: Option<&str>,
                link: &ManagedLink,
                send: bool,
            ) -> Result<bool, String> {
                let mut calls = self.0.lock().unwrap();
                calls.push((link.branch.attempt, send));
                if calls.len() == 1 {
                    return Err("lost acknowledgement".into());
                }
                Ok(true)
            }
        }
        let root = tempfile::tempdir().unwrap();
        let calls = Arc::new(Mutex::new(vec![]));
        let open_plan = || {
            ManagedPlan::new(
                root.path(),
                "plan",
                vec![
                    PlanStep::new("a", "one").reads("a"),
                    PlanStep::new("b", "two").reads("b"),
                ],
                Limits::default(),
                SubagentConfig::new("worker", "test"),
                Retire(calls.clone()),
            )
            .unwrap()
        };
        let plan = open_plan();
        let ledger = AdaptiveRun::create(
            plan.path("run", None),
            "local",
            "run",
            plan.limits.clone(),
            plan.initial.clone(),
        )
        .unwrap();
        let revision = ledger.bind_managed_attempt(1, 0, "goal", &[]).unwrap();
        let branches = ledger.claim_wave(revision, 2).unwrap();
        assert_eq!(branches.len(), 2);
        for branch in branches {
            ledger.track_child(&branch, "dest").unwrap();
            ledger
                .record_child(&branch, json!({"child":branch.attempt}))
                .unwrap();
        }
        assert_eq!(
            plan.cancel_remote("run", None).await.unwrap_err(),
            "lost acknowledgement"
        );
        assert_eq!(ledger.children().unwrap().len(), 1);
        drop(ledger);
        drop(plan);
        let reopened = open_plan();
        assert_eq!(
            reopened.reconcile_cancel("run", None).await.unwrap(),
            "cancelled"
        );
        assert!(reopened
            .ledger("run", None)
            .unwrap()
            .children()
            .unwrap()
            .is_empty());
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 3);
        assert!(calls[0].1 && calls[1].1);
        assert_ne!(calls[0].0, calls[1].0);
        assert_eq!(calls[2], (calls[0].0, false));
    }

    #[test]
    fn managed_plan_ambiguous_write_and_child_cancel_survive_takeover() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = AdaptiveRun::create(
            dir.path(),
            "store",
            "run",
            Limits::default(),
            vec![PlanStep::new("a", "write").writes("order")],
        )
        .unwrap();
        let revision = ledger.bind_managed_attempt(1, 0, "goal", &[]).unwrap();
        let branch = ledger.claim_wave(revision, 1).unwrap().pop().unwrap();
        ledger.track_child(&branch, "local").unwrap();
        ledger
            .record_child(&branch, json!({"run":"child"}))
            .unwrap();
        drop(ledger);
        let ledger = AdaptiveRun::open(dir.path(), "store", "run").unwrap();
        let revision = ledger
            .bind_managed_attempt(2, 1, "new", &["a".into()])
            .unwrap();
        assert!(ledger.merge(&branch, "late").is_err());
        assert!(ledger.claim_wave(revision, 1).unwrap().is_empty());
        assert_eq!(ledger.progress().unwrap().blocked["a"], Decision::Reconcile);
        assert!(ledger.claim_child_cancel(&branch).unwrap());
        drop(ledger);
        let ledger = AdaptiveRun::open(dir.path(), "store", "run").unwrap();
        assert!(!ledger.claim_child_cancel(&branch).unwrap());
        assert!(ledger.resolve(revision, "a", Some("premature")).is_err());
        ledger.finish_child(&branch).unwrap();
        ledger.resolve(revision, "a", Some("confirmed")).unwrap();
        assert!(ledger.progress().unwrap().complete);
        ledger.cancel().unwrap();
        assert!(!ledger.progress().unwrap().complete);
    }
}
