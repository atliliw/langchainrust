//! Bounded, durable correction for managed tasks that produce a candidate each step.
use super::{now, Next, Step, Wait};
use crate::evidence::EvidenceCheck;
use crate::quality::{Criterion, EvidenceWindow, Observation};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{sync::Arc, time::Duration};

/// Independent host verdict. Only return diagnostics safe to store and send to a model.
pub enum Verdict {
    /// A required check passed against this immutable workspace or artifact version.
    Passed {
        /// Version or digest of the checked resource.
        resource: String,
        /// Durable reference to the host's evidence.
        evidence: String,
    },
    /// A confirmed defect that another attempt can fix.
    Repair(String),
}

/// A trusted, repeatable check. Infrastructure failures should return Err.
/// The runtime may drop this future on revision, cancellation or timeout.
#[async_trait]
pub trait Verifier: Send + Sync {
    /// Check the actual work independently of the proposed answer.
    async fn verify(&self, step: &Step, candidate: &str) -> Result<Verdict, String>;
}

/// Host-selected check and retry budget. The first attempt is not a correction.
pub struct CorrectionLoop {
    pub(super) version: String,
    pub(super) max_repairs: u32,
    verifier: Arc<dyn Verifier>,
}

#[derive(Serialize, Deserialize)]
struct Feedback {
    verifier: String,
    revision: u64,
    repairs: u32,
    diagnostic: String,
    // A legacy checkpoint has no prior fingerprint. Preserve its repair count.
    #[serde(default)]
    fingerprint: Option<String>,
    // Pause and Continue advance the control revision without changing the goal.
    // Older checkpoints fall back to the original exact-revision check.
    #[serde(default)]
    goal: Option<String>,
}

fn goal_key(step: &Step) -> String {
    // The worker may decorate step.input with schema, history and diagnostics.
    // Only the host's ordered instructions survive unchanged across those calls.
    let mut hash = Sha256::new();
    hash.update(b"managed-correction/goal/v1");
    for text in &step.instructions {
        hash.update((text.len() as u64).to_be_bytes());
        hash.update(text.as_bytes());
    }
    format!("{:x}", hash.finalize())
}

impl Feedback {
    fn applies_to(&self, step: &Step) -> bool {
        match &self.goal {
            None => self.revision == step.version,
            Some(goal) => {
                *goal == goal_key(step) && (self.revision == step.version || step.answer.is_none())
            }
        }
    }
}

impl CorrectionLoop {
    /// Use a new verifier version whenever the acceptance contract changes.
    pub fn new(
        version: impl Into<String>,
        max_repairs: u32,
        verifier: Arc<dyn Verifier>,
    ) -> Result<Self, String> {
        let version = version.into();
        if !super::valid(&version) {
            return Err("invalid verifier version".into());
        }
        Ok(Self {
            version,
            max_repairs,
            verifier,
        })
    }

    /// Stable verifier contract and maximum number of repair attempts.
    pub fn identity(&self) -> (&str, u32) {
        (&self.version, self.max_repairs)
    }

    fn state(&self, step: &Step) -> Result<Option<Feedback>, String> {
        if step.checkpoint.is_null() {
            return Ok(None);
        }
        let saved: Feedback = serde_json::from_value(step.checkpoint.clone())
            .map_err(|_| "invalid correction checkpoint")?;
        if saved.verifier != self.version
            || saved.repairs == 0
            || saved.repairs > self.max_repairs
            || saved.revision > step.version
            || saved.diagnostic.trim().is_empty()
            || saved.diagnostic.len() > 8192
            || [&saved.goal, &saved.fingerprint]
                .into_iter()
                .flatten()
                .any(|digest| {
                    digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
                })
        {
            return Err("incompatible correction checkpoint".into());
        }
        Ok(Some(saved))
    }

    /// Retain diagnostics across manual holds, never across changed instructions.
    pub fn feedback(&self, step: &Step) -> Result<Option<String>, String> {
        Ok(self
            .state(step)?
            .filter(|s| s.applies_to(step))
            .map(|s| s.diagnostic))
    }

    /// Schedule a new attempt through the managed worker, keeping the operation ledger.
    pub async fn repair(&self, step: &Step, diagnostic: String) -> Result<Next, String> {
        self.repair_candidate(step, None, diagnostic).await
    }

    /// Bind a repair to rejected output, including malformed typed responses.
    /// The raw candidate is never copied to the checkpoint.
    pub async fn repair_candidate(
        &self,
        step: &Step,
        candidate: Option<&str>,
        diagnostic: String,
    ) -> Result<Next, String> {
        if !step.current().await? || !step.unresolved_operations().await?.is_empty() {
            return Err("correction requires a current step with resolved operations".into());
        }
        let prior = self.state(step)?;
        let repairs = prior.as_ref().map_or(0, |s| s.repairs);
        let previous = prior
            .as_ref()
            .filter(|s| s.applies_to(step))
            .and_then(|s| s.fingerprint.as_deref());
        let fingerprint = lc_agents::correction_policy::checked_repair(
            &self.version,
            repairs,
            self.max_repairs,
            previous,
            candidate,
            &diagnostic,
        )?;
        let state = Feedback {
            verifier: self.version.clone(),
            revision: step.version,
            repairs: repairs + 1,
            fingerprint: Some(fingerprint),
            goal: Some(goal_key(step)),
            diagnostic,
        };
        // An immediate wake must not depend on the worker clock matching PostgreSQL.
        let mut wait = Wait::timer(0, serde_json::json!(state));
        wait.due = Some(0);
        Ok(Next::Wait(wait))
    }

    /// Use from ManagedTask::assess_candidate to publish evidence or checkpoint a repair.
    pub async fn assess(
        &self,
        step: &Step,
        candidate: String,
    ) -> Result<(Next, Option<EvidenceWindow>), String> {
        if !step.current().await? || !step.unresolved_operations().await?.is_empty() {
            return Err("verification requires a current step with resolved operations".into());
        }
        self.state(step)?;
        let verdict = tokio::select! {
            biased;
            changed = step.wait_until_invalidated() => {
                changed?;
                return Err("verification superseded".into());
            }
            result = tokio::time::timeout(Duration::from_secs(120), self.verifier.verify(step,&candidate)) => {
                result.map_err(|_| "verification timed out")??
            }
        };
        match verdict {
            Verdict::Repair(reason) => Ok((
                self.repair_candidate(step, Some(&candidate), reason)
                    .await?,
                None,
            )),
            Verdict::Passed { resource, evidence } => {
                lc_agents::correction_policy::check_evidence(&resource, &evidence)?;
                let at = match &step.store {
                    super::StepStore::Sqlite(_) => now(),
                    super::StepStore::External(backend) => backend.now_ms().await?,
                    #[cfg(feature = "managed-postgres")]
                    super::StepStore::Postgres(store) => {
                        store.observation_time().await.map_err(|e| e.to_string())?
                    }
                };
                let criterion = Criterion {
                    id: "host-verification".into(),
                    verifier: self.version.clone(),
                    resource,
                    source: "managed-host".into(),
                    required: true,
                    ttl_ms: 60_000,
                };
                let mut window = EvidenceWindow::new(
                    &step.run_id,
                    step.version,
                    at.checked_add(criterion.ttl_ms)
                        .ok_or("verification timestamp overflow")?,
                    vec![criterion.clone()],
                )?;
                let check =
                    EvidenceCheck::passed(&criterion.id, &criterion.verifier, &criterion.resource)
                        .with_evidence(evidence);
                window.record(
                    &step.run_id,
                    Observation {
                        revision: step.version,
                        at_ms: at,
                        criterion,
                        check,
                    },
                    at,
                )?;
                Ok((Next::Done(candidate), Some(window)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managed::{open, Action, Command, ManagedTask};
    use lc_agents::durable::RunEventKind;
    use std::sync::Mutex;

    struct Reject;
    #[async_trait]
    impl Verifier for Reject {
        async fn verify(&self, _: &Step, _: &str) -> Result<Verdict, String> {
            Ok(Verdict::Repair("bad output".into()))
        }
    }
    struct Attempt(CorrectionLoop, Arc<Mutex<Vec<Option<String>>>>);
    #[async_trait]
    impl ManagedTask for Attempt {
        async fn step(&self, s: Step) -> Result<Next, String> {
            let feedback = self.0.feedback(&s)?;
            self.1.lock().unwrap().push(feedback);
            Ok(Next::Done("unverified".into()))
        }
        async fn assess_candidate(
            &self,
            step: &Step,
            output: String,
        ) -> Result<(Next, Option<EvidenceWindow>), String> {
            self.0.assess(step, output).await
        }
    }
    #[tokio::test]
    async fn correction_hold_survives_restart_without_resetting_stall_detection() {
        for edit in [
            None,
            Some(Action::Append {
                text: "new constraint".into(),
            }),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let reopen = || {
                open(
                    dir.path().join("state"),
                    Attempt(
                        CorrectionLoop::new("reject", 5, Arc::new(Reject)).unwrap(),
                        seen.clone(),
                    ),
                )
                .unwrap()
            };
            let first = reopen();
            let id = first.submit("review".into()).await.unwrap();
            first.process_one().await.unwrap();
            first.pause(&id).await.unwrap();
            let edited = edit.is_some();
            if let Some(action) = edit {
                first
                    .command(
                        &id,
                        None,
                        Command {
                            id: "edit".into(),
                            expected: 1,
                            action,
                        },
                    )
                    .await
                    .unwrap();
            }
            drop(first);
            let second = reopen();
            second.resume(&id).await.unwrap();
            second.process_one().await.unwrap();
            assert_eq!(
                *seen.lock().unwrap(),
                vec![None, (!edited).then(|| "bad output".into())]
            );
            let failed = second.events(&id).await.unwrap().iter().any(|event| {
                matches!(
                    &event.event, RunEventKind::RunFailed {error} if error.contains("no progress")
                )
            });
            assert_eq!(failed, !edited);
            if !edited {
                assert!(second.process_one().await.unwrap().is_none());
            }
        }
    }

    #[tokio::test]
    async fn correction_limit_survives_restart_and_discards_superseded_feedback() {
        for revise in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let reopen = || {
                open(
                    dir.path().join("state"),
                    Attempt(
                        CorrectionLoop::new("reject", 1, Arc::new(Reject)).unwrap(),
                        seen.clone(),
                    ),
                )
                .unwrap()
            };
            let first = reopen();
            let id = first.submit("initial".into()).await.unwrap();
            first.process_one().await.unwrap();
            drop(first);
            let second = reopen();
            if revise {
                second
                    .command(
                        &id,
                        None,
                        Command {
                            id: "new".into(),
                            expected: 0,
                            action: Action::Revise {
                                text: "changed".into(),
                            },
                        },
                    )
                    .await
                    .unwrap();
            }
            second.process_one().await.unwrap();
            assert!(second.process_one().await.unwrap().is_none());
            let events = second.events(&id).await.unwrap();
            assert!(events.iter().any(|e|matches!(&e.event,RunEventKind::RunFailed{error} if error.contains("budget exhausted"))));
            assert!(!events
                .iter()
                .any(|e| matches!(e.event, RunEventKind::RunFinished { .. })));
            assert_eq!(
                *seen.lock().unwrap(),
                vec![None, (!revise).then(|| "bad output".into())]
            );
        }
    }
}
