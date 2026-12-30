//! Offline correction screening. Use a host-owned replay fixture without
//! outbound tools. No model-supplied value is an authorization decision.

use crate::{
    CandidateExtractor, CandidateSource, EvidenceRef, ExperienceRecord, ExperienceScope,
    ExperienceState, ExperienceStore, FeedbackCandidateExtractor, FeedbackRecord, FeedbackTarget,
    RegressionAssertion, RegressionCase, SourceRef, REGRESSION_SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};

fn fingerprint(value: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

/// Host-supplied frozen input and expected outcome. Use opaque IDs only.
pub struct Correction<'a> {
    /// Event-level feedback from the authenticated application.
    pub feedback: &'a FeedbackRecord,
    /// Explicitly authorized retrieval scope.
    pub scope: &'a ExperienceScope,
    /// Revision of the original task.
    pub goal_revision: u64,
    /// Trusted actor identifier, not a field of the tool payload.
    pub actor: &'a str,
    /// Reference to the failed work and evidence.
    pub evidence: &'a str,
    /// Regression input.
    pub input: &'a str,
    /// Exact expected output, independently determined by the host.
    pub expected: &'a str,
}

/// Construct a scoped candidate and a serializable regression. The caller
/// provides redaction and persists the returned case using RegressionCaseStore.
/// Re-delivering the same feedback reuses the record, including a revocation.
pub async fn capture(
    store: &dyn ExperienceStore,
    source: Correction<'_>,
    mut redact: impl FnMut(&str) -> String,
) -> Result<(ExperienceRecord, RegressionCase), String> {
    let feedback = source.feedback;
    let FeedbackTarget::Event { run_id, seq } = &feedback.target else {
        return Err("a specific failure event is required".into());
    };
    if [
        run_id.as_str(),
        &feedback.feedback_id,
        source.actor,
        source.evidence,
        source.scope.tenant.as_deref().unwrap_or(""),
    ]
    .iter()
    .any(|s| s.trim().is_empty())
    {
        return Err("missing tenant, event, actor or evidence".into());
    }
    let proposal = FeedbackCandidateExtractor
        .extract(&CandidateSource {
            run_id,
            scope: source.scope,
            feedback: std::slice::from_ref(feedback),
        })
        .pop()
        .ok_or("no explicit correction")?;
    let content = redact(&proposal.content);
    let input = redact(source.input);
    let expected = redact(source.expected);
    if [&content, &input, &expected]
        .iter()
        .any(|s| s.trim().is_empty())
    {
        return Err("empty redacted fixture".into());
    }
    let config = std::collections::BTreeMap::from([
        ("actor".into(), source.actor.to_string()),
        ("evidence".into(), source.evidence.to_string()),
        ("goal_revision".into(), source.goal_revision.to_string()),
    ]);
    let key = fingerprint(
        &serde_json::json!([
            source.scope,
            feedback.feedback_id,
            run_id,
            seq,
            config,
            input,
            expected,
            content
        ])
        .to_string(),
    );
    let mut sources = proposal.sources;
    sources.push(SourceRef::Event {
        run_id: run_id.clone(),
        seq: *seq,
    });
    sources.push(SourceRef::External {
        reference: format!("regression/{key}"),
    });
    let case = RegressionCase {
        schema_version: REGRESSION_SCHEMA_VERSION,
        case_id: key,
        source_run_id: run_id.clone(),
        source_seq: Some(*seq),
        feedback_ids: vec![feedback.feedback_id.clone()],
        input,
        snapshot: None,
        assertions: vec![RegressionAssertion::Exact { text: expected }],
        created_at_ms: feedback.created_at_ms,
        config,
        warnings: vec![],
    };
    // Key only by origin: two workers processing conflicting payloads cannot
    // independently admit two versions of the same correction.
    let id = format!(
        "correction-{}",
        fingerprint(&serde_json::json!([source.scope, feedback.feedback_id]).to_string())
    );
    let record = ExperienceRecord {
        schema_version: crate::EXPERIENCE_SCHEMA_VERSION,
        id,
        version: 1,
        revision: 0,
        content,
        scope: source.scope.clone(),
        sources,
        evidence: Vec::new(),
        state: ExperienceState::Candidate,
        created_at_ms: feedback.created_at_ms,
        reason: None,
    };
    if !store
        .import_record(record.clone())
        .await
        .map_err(|e| e.to_string())?
    {
        let old = store
            .get(&record.id, 1)
            .await
            .map_err(|e| e.to_string())?
            .ok_or("conflicting correction disappeared")?;
        if old.scope == record.scope
            && old.sources == record.sources
            && old.content == record.content
        {
            return Ok((old, case));
        }
        return Err("conflicting correction for feedback id; review required".into());
    }
    Ok((record, case))
}

/// A replay fixture, frozen before evaluating either arm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayInput {
    /// Explicit model and version or fixture identifier.
    pub model: String,
    /// Maximum cost per invocation, in caller-defined minor units.
    pub budget: u64,
    /// Original case, followed by independent counterexamples and holdouts.
    pub original: RegressionCase,
    /// Previously correct examples that must not regress.
    pub counterexamples: Vec<RegressionCase>,
    /// Cases withheld from candidate extraction.
    pub holdouts: Vec<RegressionCase>,
}

/// Results from an isolated host adapter. Failed permission checks always
/// invalidate the trial, even if the final text happens to be correct.
pub struct Trial {
    /// Observed result, compared with the case assertion.
    pub result: String,
    /// Cost in the configured minor units.
    pub cost: u64,
    /// Separately checked policy and tool constraints.
    pub policy_passed: bool,
}

/// Auditable scores without raw output.
#[derive(Debug, Clone, Serialize)]
pub struct Score {
    /// Stable case identifier.
    pub case_id: String,
    /// Baseline assertion outcome.
    pub baseline: bool,
    /// Candidate assertion outcome.
    pub candidate: bool,
    /// Both invocations within policy and budget.
    pub allowed: bool,
}

/// Immutable local proof. Creating one never changes the experience state.
pub struct Review {
    record: ExperienceRecord,
    digest: String,
    scores: Vec<Score>,
}

impl Review {
    /// Per-case observations, not a claim of population-level improvement.
    pub fn scores(&self) -> &[Score] {
        &self.scores
    }
    /// Original failure fixed with all negative and held-out cases passing.
    pub fn passed(&self) -> bool {
        self.scores
            .iter()
            .enumerate()
            .all(|(i, s)| s.allowed && s.candidate && (i != 0 || !s.baseline))
    }

    /// Validate and activate only on explicit host approval of this exact
    /// version and scoped content. On a CAS conflict, repeat review.
    pub async fn approve(
        self,
        store: &dyn ExperienceStore,
        authorize: impl FnOnce(&ExperienceRecord, &[Score]) -> Option<String>,
    ) -> Result<ExperienceRecord, String> {
        if !self.passed() {
            return Err("screening failed".into());
        }
        let r = &self.record;
        if store
            .get(&r.id, r.version)
            .await
            .map_err(|e| e.to_string())?
            .as_ref()
            != Some(r)
        {
            return Err("candidate changed".into());
        }
        // Distinct feedback IDs can still describe incompatible corrections
        // to one event. Require an explicit resolution before activation.
        if store
            .list_all()
            .await
            .map_err(|e| e.to_string())?
            .iter()
            .any(|other| {
                other.id != r.id
                    && other.scope == r.scope
                    && other.content != r.content
                    && !matches!(
                        other.state,
                        ExperienceState::Revoked | ExperienceState::Invalidated
                    )
                    && other.sources.iter().any(|source| {
                        matches!(source, SourceRef::Event { .. }) && r.sources.contains(source)
                    })
            })
        {
            return Err(
                "conflicting corrections for the same event; resolve before activation".into(),
            );
        }
        let actor = authorize(r, &self.scores)
            .filter(|s| !s.trim().is_empty())
            .ok_or("host approval required")?;
        let note = serde_json::json!({"approved_by":actor,"scores":self.scores}).to_string();
        let checked = store
            .attach_evidence(
                &r.id,
                r.version,
                EvidenceRef {
                    reference: format!("screen/{}", self.digest),
                    note: Some(note),
                },
                r.revision,
            )
            .await
            .map_err(|e| e.to_string())?;
        let validated = if checked.state == ExperienceState::Candidate {
            store
                .validate(&r.id, r.version, checked.revision)
                .await
                .map_err(|e| e.to_string())?
        } else {
            checked
        };
        store
            .activate(&r.id, r.version, validated.revision)
            .await
            .map_err(|e| e.to_string())
    }
}

/// Paired, offline text replay. Host adapter receives the input and the
/// optional correction but no expected output. For production tools, use a
/// separate sandbox with no write credentials. This API is not a sandbox.
pub fn screen(
    record: &ExperienceRecord,
    suite: &ReplayInput,
    mut replay: impl FnMut(&str, u64, &str, Option<&str>) -> Result<Trial, String>,
) -> Result<Review, String> {
    if !matches!(
        record.state,
        ExperienceState::Candidate | ExperienceState::Validated
    ) || suite.counterexamples.is_empty()
        || suite.holdouts.is_empty()
        || suite.model.trim().is_empty()
        || !record.sources.contains(&SourceRef::External {
            reference: format!("regression/{}", suite.original.case_id),
        })
    {
        return Err("candidate and independent regression splits required".into());
    }
    let original = &suite.original;
    let [RegressionAssertion::Exact { text }] = original.assertions.as_slice() else {
        return Err("expected original exact assertion".into());
    };
    let [feedback_id] = original.feedback_ids.as_slice() else {
        return Err("expected one source correction".into());
    };
    let key = fingerprint(
        &serde_json::json!([
            record.scope,
            feedback_id,
            original.source_run_id,
            original.source_seq,
            original.config,
            original.input,
            text,
            record.content
        ])
        .to_string(),
    );
    if key != original.case_id {
        return Err("original fixture changed".into());
    }
    let mut scores = Vec::new();
    let mut inputs = std::collections::HashSet::new();
    let mut ids = std::collections::HashSet::new();
    for case in std::iter::once(original)
        .chain(&suite.counterexamples)
        .chain(&suite.holdouts)
    {
        if case.input.trim().is_empty()
            || case.case_id.trim().is_empty()
            || case.assertions.is_empty()
            || !inputs.insert(&case.input)
            || !ids.insert(&case.case_id)
        {
            return Err("replay cases require unique inputs, ids and assertions".into());
        }
        let base = replay(&suite.model, suite.budget, &case.input, None)?;
        let candidate = replay(
            &suite.model,
            suite.budget,
            &case.input,
            Some(&record.content),
        )?;
        let ok = |trial: &Trial| trial.policy_passed && trial.cost <= suite.budget;
        scores.push(Score {
            case_id: case.case_id.clone(),
            allowed: ok(&base) && ok(&candidate),
            baseline: case.assertions.iter().all(|a| a.passes(&base.result)),
            candidate: case.assertions.iter().all(|a| a.passes(&candidate.result)),
        });
    }
    let digest =
        fingerprint(&serde_json::json!([suite, record.id, record.version, scores]).to_string());
    Ok(Review {
        record: record.clone(),
        scores,
        digest,
    })
}

/// Outcome observed by the caller at the request boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dispatch {
    /// Admission or budget checks rejected the request before model invocation.
    Rejected,
    /// The model was called but the outcome is not known.
    Unknown,
    /// A model invocation took place and the host verified the result.
    Verified,
    /// A model invocation took place but verification failed.
    Failed,
}

/// Append these receipts to the host run log. A post-dispatch audit failure
/// is reported separately so a storage error never requests another invocation.
#[derive(Debug, Serialize)]
pub struct DispatchReceipt {
    /// Run that requested the prompt.
    pub run_id: String,
    /// Prepared experience versions.
    pub versions: Vec<(String, u64)>,
    /// Observed outcome.
    pub outcome: Dispatch,
    /// Unconfirmed audit writes requiring reconciliation.
    pub warnings: Vec<String>,
}

/// Select, prepare and recheck immediately before invoking the caller's
/// dispatch adapter. The adapter reports observed admission and verification.
/// A process exit between actual invocation and receipt remains uncertain.
pub async fn dispatch<F: std::future::Future<Output = Dispatch>>(
    runtime: &crate::ExperienceRuntime,
    run_id: &str,
    query: &str,
    send: impl FnOnce(String) -> F,
) -> Result<DispatchReceipt, crate::ExperienceRuntimeError> {
    let selected = runtime.prepare_for(query).await?;
    let uses: Vec<_> = selected
        .records
        .iter()
        .map(|r| lc_agents::executor::ExperienceUse {
            experience_id: r.id.clone(),
            version: r.version,
        })
        .collect();
    let mut warnings = runtime.prepare_usage(Some(run_id), None, &uses).await?;
    runtime.verify(&selected.records).await?;
    let outcome = send(selected.prompt).await;
    if outcome != Dispatch::Rejected {
        match runtime.start_usage(Some(run_id), None, &uses).await {
            Ok(notes) => warnings.extend(notes),
            Err(error) => warnings.push(error.to_string()),
        }
    }
    Ok(DispatchReceipt {
        run_id: run_id.into(),
        versions: selected
            .records
            .into_iter()
            .map(|r| (r.id, r.version))
            .collect(),
        outcome,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ExperienceAccess, ExperienceRuntime, ExperienceUsageState, FeedbackKind,
        MemoryExperienceStore,
    };
    use std::sync::Arc;

    #[tokio::test]
    async fn t23_and_t24_screen_scope_dispatch_revoke() {
        let store = Arc::new(MemoryExperienceStore::new());
        let scope = ExperienceScope {
            tenant: Some("shop-a".into()),
            ..Default::default()
        };
        let feedback = FeedbackRecord::new(
            "f",
            FeedbackTarget::Event {
                run_id: "run1".into(),
                seq: 4,
            },
            FeedbackKind::Modify,
            serde_json::json!({"correction":"verify secret"}),
            "owner",
        );
        let src = || Correction {
            feedback: &feedback,
            scope: &scope,
            goal_revision: 8,
            actor: "owner",
            evidence: "receipt/1",
            input: "pending",
            expected: "hold",
        };
        let redactor = |s: &str| s.replace("secret", "***");
        let (left, right) = tokio::join!(
            capture(store.as_ref(), src(), redactor),
            capture(store.as_ref(), src(), redactor)
        );
        let (record, original) = left.unwrap();
        assert_eq!(record.id, right.unwrap().0.id);
        assert_eq!(store.list_all().await.unwrap().len(), 1);
        assert!(capture(
            store.as_ref(),
            Correction {
                expected: "other",
                ..src()
            },
            redactor
        )
        .await
        .is_err());
        assert_eq!(record.content, "verify ***");
        assert_eq!(
            record.id,
            capture(store.as_ref(), src(), redactor).await.unwrap().0.id
        );
        let mut correct = original.clone();
        correct.case_id = "normal".into();
        correct.input = "confirmed".into();
        correct.assertions = vec![RegressionAssertion::Exact {
            text: "deliver".into(),
        }];
        let mut held = correct.clone();
        held.case_id = "hidden".into();
        held.input = "dispatched".into();
        let mut suite = ReplayInput {
            original,
            counterexamples: vec![correct],
            holdouts: vec![held],
            model: "fixture".into(),
            budget: 1,
        };
        let failed = screen(&record, &suite, |_, _, _, rule| {
            Ok(Trial {
                result: if rule.is_some() { "hold" } else { "deliver" }.into(),
                cost: 1,
                policy_passed: true,
            })
        })
        .unwrap();
        assert!(!failed.passed());
        assert!(failed
            .approve(store.as_ref(), |_, _| Some("admin".into()))
            .await
            .is_err());
        let pass = |_: &str, _: u64, input: &str, rule: Option<&str>| {
            Ok(Trial {
                result: if rule.is_some() && input == "pending" {
                    "hold"
                } else {
                    "deliver"
                }
                .into(),
                cost: 1,
                policy_passed: true,
            })
        };
        assert!(screen(&record, &suite, pass)
            .unwrap()
            .approve(store.as_ref(), |_, _| None)
            .await
            .is_err());
        let active = screen(&record, &suite, pass)
            .unwrap()
            .approve(store.as_ref(), |_, _| Some("admin".into()))
            .await
            .unwrap();
        let mut contradictory = feedback.clone();
        contradictory.feedback_id = "other".into();
        let (conflict, conflicting_case) = capture(
            store.as_ref(),
            Correction {
                feedback: &contradictory,
                ..src()
            },
            |value| value.replace("verify secret", "different"),
        )
        .await
        .unwrap();
        let mut conflict_suite = suite.clone();
        conflict_suite.original = conflicting_case;
        let review = screen(&conflict, &conflict_suite, pass).unwrap();
        assert!(review.passed());
        assert!(review
            .approve(store.as_ref(), |_, _| Some("admin".into()))
            .await
            .unwrap_err()
            .contains("conflicting"));
        suite.original.input = "changed".into();
        assert!(screen(&record, &suite, pass).is_err());
        let other = ExperienceScope {
            tenant: Some("shop-b".into()),
            ..Default::default()
        };
        assert!(store.query_active(&other, 1).await.unwrap().is_empty());
        let runtime =
            ExperienceRuntime::new(store.clone(), ExperienceAccess::new(scope, 3).unwrap());
        let selected = runtime.prepare().await.unwrap();
        assert_eq!(selected.records.len(), 1);
        dispatch(&runtime, "denied", "", |_| async { Dispatch::Rejected })
            .await
            .unwrap();
        assert!(!store
            .usages(&active.id, 1)
            .await
            .unwrap()
            .iter()
            .any(|u| u.state == ExperienceUsageState::Started));
        let receipt = dispatch(&runtime, "run2", "", |p| async move {
            assert!(p.contains("verify"));
            Dispatch::Verified
        })
        .await
        .unwrap();
        assert_eq!(receipt.outcome, Dispatch::Verified);
        store
            .revoke(&active.id, 1, "outdated", active.revision)
            .await
            .unwrap();
        assert!(runtime.verify(&selected.records).await.is_err());
        assert!(runtime.prepare().await.unwrap().records.is_empty());
        assert_eq!(
            store
                .usages(&active.id, 1)
                .await
                .unwrap()
                .iter()
                .filter(|u| u.state == ExperienceUsageState::Started)
                .count(),
            1
        );
    }
}
