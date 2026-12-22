//! Deterministic end-to-end coverage for the expanded 0.36.0 experience loop.
//!
//! Runs without network, model or real side effects.

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::sync::Arc;

    use async_trait::async_trait;
    use serde_json::json;

    use crate::{
        compare_failure_variants, export_shared_jsonl, extract_and_propose, import_shared_jsonl,
        CandidateSource, EnvironmentSnapshotRef, EvidenceRef, ExperienceAccess, ExperienceIndex,
        ExperienceRuntime, ExperienceScope, ExperienceStore, FailureVariant,
        FeedbackCandidateExtractor, FeedbackKind, FeedbackRecord, FeedbackTarget,
        FileRegressionCaseStore, LexicalExperienceIndex, LocalWorkspaceAdapter,
        MemoryExperienceStore, RegressionAgent, RegressionAgentFactory, RegressionAssertion,
        RegressionCase, RegressionCaseStore, RegressionRunner, ShareAction, ShareAuthorizer,
        StandardRegressionVerifier, UsageAuditMode, VariantRelation,
    };

    struct AllowAll;
    impl ShareAuthorizer for AllowAll {
        fn authorize(&self, _: ShareAction, _: &ExperienceScope) -> bool {
            true
        }
    }

    struct FixedAgent {
        answer: &'static str,
    }
    #[async_trait]
    impl RegressionAgent for FixedAgent {
        async fn run(&self, _: &str, _: &Path) -> Result<String, String> {
            Ok(self.answer.to_string())
        }
    }
    struct FixedFactory {
        answer: &'static str,
    }
    impl RegressionAgentFactory for FixedFactory {
        fn create(&self, _: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Ok(Arc::new(FixedAgent {
                answer: self.answer,
            }))
        }
    }

    fn scope(project: &str) -> ExperienceScope {
        ExperienceScope {
            project: Some(project.to_string()),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn expanded_loop_covers_runtime_candidates_index_sharing_and_failure_compare() {
        let store = Arc::new(MemoryExperienceStore::new());
        let checkout = scope("checkout");

        // Feedback → candidate.
        let feedback = FeedbackRecord::new(
            "fb-1",
            FeedbackTarget::Run {
                run_id: "run-1".to_string(),
            },
            FeedbackKind::Comment,
            json!({"text": "Keep the checkout crate on Rust 1.85."}),
            "e2e",
        );
        let source = CandidateSource {
            run_id: "run-1",
            scope: &checkout,
            feedback: std::slice::from_ref(&feedback),
        };
        let summary = extract_and_propose(store.as_ref(), &FeedbackCandidateExtractor, &source)
            .await
            .unwrap();
        assert_eq!(summary.created, 1);
        let candidate = store.list_all().await.unwrap().remove(0);

        // Candidate → validated → active.
        let with_evidence = store
            .attach_evidence(
                &candidate.id,
                candidate.version,
                EvidenceRef {
                    reference: "ci:msrv".to_string(),
                    note: None,
                },
                candidate.revision,
            )
            .await
            .unwrap();
        let validated = store
            .validate(&candidate.id, candidate.version, with_evidence.revision)
            .await
            .unwrap();
        let active = store
            .activate(&candidate.id, candidate.version, validated.revision)
            .await
            .unwrap();

        // Runtime injection records use.
        let runtime = ExperienceRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperienceStore>,
            ExperienceAccess::new(checkout.clone(), 10).unwrap(),
        )
        .with_audit_mode(UsageAuditMode::Strict);
        let injected = runtime.inject(Some("run-2"), Some("case-1")).await.unwrap();
        assert!(injected.prompt.contains("Rust 1.85"));
        assert_eq!(
            store
                .usages(&active.id, active.version)
                .await
                .unwrap()
                .len(),
            1
        );

        // Retrieval index.
        let index = LexicalExperienceIndex::new();
        index.rebuild(store.as_ref()).await.unwrap();
        assert_eq!(
            index
                .search(store.as_ref(), "rust", &checkout, 10)
                .await
                .unwrap()
                .len(),
            1
        );

        // Sharing imports a candidate in another scope.
        let exported = export_shared_jsonl(store.as_ref(), &checkout, &AllowAll)
            .await
            .unwrap();
        let recipient = MemoryExperienceStore::new();
        let imported = import_shared_jsonl(&recipient, &exported, &scope("other-team"), &AllowAll)
            .await
            .unwrap();
        assert_eq!(imported.created, 1);
        assert!(recipient
            .list_all()
            .await
            .unwrap()
            .iter()
            .all(|record| record.scope == scope("other-team")));

        // Failure comparison from one snapshot.
        let dir = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(dir.path().join("managed")).unwrap();
        let work = dir.path().join("managed/work");
        std::fs::create_dir_all(&work).unwrap();
        let snapshot = adapter.capture("run-1", 0, "e2e", &work).unwrap();
        let case = RegressionCase {
            schema_version: crate::REGRESSION_SCHEMA_VERSION,
            case_id: "failed-task".to_string(),
            source_run_id: "run-1".to_string(),
            source_seq: None,
            feedback_ids: vec!["fb-1".to_string()],
            input: "task".to_string(),
            snapshot: Some(EnvironmentSnapshotRef {
                id: snapshot.id,
                description: "e2e".to_string(),
                artifacts: Vec::new(),
            }),
            assertions: vec![RegressionAssertion::Contains {
                text: "ok".to_string(),
            }],
            created_at_ms: 0,
            config: BTreeMap::new(),
            warnings: Vec::new(),
        };
        let store_cases = FileRegressionCaseStore::new(dir.path().join("cases")).unwrap();
        store_cases.put(case.clone()).await.unwrap();
        let comparison = compare_failure_variants(
            &case,
            &adapter,
            dir.path(),
            &[
                FailureVariant {
                    label: "baseline".to_string(),
                    factory: Arc::new(FixedFactory { answer: "no" }),
                    config: BTreeMap::from([("model".to_string(), "a".to_string())]),
                    config_verified: true,
                },
                FailureVariant {
                    label: "candidate".to_string(),
                    factory: Arc::new(FixedFactory { answer: "ok" }),
                    config: BTreeMap::from([("model".to_string(), "b".to_string())]),
                    config_verified: true,
                },
            ],
            &StandardRegressionVerifier,
        )
        .await
        .unwrap();
        assert_eq!(comparison.variants[1].relation, VariantRelation::Rescued);
        assert_eq!(comparison.variants[1].factor, crate::FactorStatus::Single);

        // Revocation stops retrieval/injection.
        store
            .revoke(&active.id, active.version, "done", active.revision)
            .await
            .unwrap();
        assert!(index
            .search(store.as_ref(), "rust", &checkout, 10)
            .await
            .unwrap()
            .is_empty());
        assert!(matches!(
            runtime.inject(Some("run-3"), None).await,
            Ok(result) if result.records.is_empty()
        ));
        let _ = RegressionRunner::run(
            &case,
            &FixedFactory { answer: "ok" },
            &adapter,
            dir.path(),
            &StandardRegressionVerifier,
        )
        .await;
    }
}
