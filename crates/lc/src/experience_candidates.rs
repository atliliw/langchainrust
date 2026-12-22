//! Automatic candidate extraction from feedback (0.36.0, opt-in).
//!
//! Extraction only creates `Candidate` records. It never validates or activates
//! them, never grants permissions, and never turns feedback into a global rule.
//! Hosts configure the extractor; the default one turns explicit correction
//! text into a scoped candidate tied to its feedback and run.

use crate::{
    ExperienceDraft, ExperienceError, ExperienceScope, ExperienceStore, FeedbackKind,
    FeedbackRecord, SourceRef,
};

/// One run's feedback, ready for extraction.
#[derive(Debug, Clone, Copy)]
pub struct CandidateSource<'a> {
    /// Run the feedback belongs to.
    pub run_id: &'a str,
    /// Scope the host authorizes for the resulting candidates.
    pub scope: &'a ExperienceScope,
    /// Feedback records to consider.
    pub feedback: &'a [FeedbackRecord],
}

/// A proposed candidate before it enters the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateProposal {
    /// Candidate text (already subject to the host's redaction policy).
    pub content: String,
    /// Exact scope.
    pub scope: ExperienceScope,
    /// Provenance.
    pub sources: Vec<SourceRef>,
    /// Stable key used to skip duplicates.
    pub dedupe_key: String,
}

/// Pluggable extractor.
pub trait CandidateExtractor: Send + Sync {
    /// Produces candidate proposals. Invalid or empty feedback is skipped.
    fn extract(&self, source: &CandidateSource<'_>) -> Vec<CandidateProposal>;
}

/// Default extractor: explicit comment/modify/reject text becomes a candidate.
///
/// Accept decisions carry no correction text and are ignored.
#[derive(Debug, Default, Clone, Copy)]
pub struct FeedbackCandidateExtractor;

impl CandidateExtractor for FeedbackCandidateExtractor {
    fn extract(&self, source: &CandidateSource<'_>) -> Vec<CandidateProposal> {
        let mut proposals = Vec::new();
        for record in source.feedback {
            if !matches!(
                record.kind,
                FeedbackKind::Comment | FeedbackKind::Modify | FeedbackKind::Reject
            ) {
                continue;
            }
            // The caller supplies one run id; feedback targeting another run
            // must not be attributed to it.
            if record.target.run_id() != source.run_id {
                continue;
            }
            let Some(content) = feedback_text(record) else {
                continue;
            };
            if content.is_empty() || content.chars().count() > 4000 {
                continue;
            }
            let sources = vec![
                SourceRef::Run {
                    run_id: source.run_id.to_string(),
                },
                SourceRef::Feedback {
                    feedback_id: record.feedback_id.clone(),
                },
            ];
            proposals.push(CandidateProposal {
                dedupe_key: dedupe_key(&content, source.scope, &record.feedback_id),
                content,
                scope: source.scope.clone(),
                sources,
            });
        }
        proposals
    }
}

fn feedback_text(record: &FeedbackRecord) -> Option<String> {
    for key in ["text", "correction", "reason", "comment"] {
        if let Some(value) = record.raw_payload.get(key).and_then(|value| value.as_str()) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn dedupe_key(content: &str, scope: &ExperienceScope, feedback_id: &str) -> String {
    let serialized = serde_json::json!({
        "content": content,
        "scope": scope,
        "feedback_id": feedback_id,
    });
    lc_core::decision::content_hash(&serialized.to_string())
}

/// Result of proposing candidates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CandidateImportSummary {
    /// New candidates.
    pub created: usize,
    /// Candidates whose dedupe key or source already existed.
    pub skipped_duplicates: usize,
}

/// Creates candidates, skipping proposals already represented in `store`.
///
/// Duplicate detection looks at existing candidates with the same content and
/// a matching feedback source. Existing active records with the same content
/// also suppress a duplicate candidate.
pub async fn propose_candidates(
    store: &dyn ExperienceStore,
    proposals: &[CandidateProposal],
) -> Result<CandidateImportSummary, ExperienceError> {
    let existing = store.list_all().await?;
    let mut seen = std::collections::HashSet::new();
    let mut summary = CandidateImportSummary::default();
    for proposal in proposals {
        if !seen.insert(proposal.dedupe_key.clone()) {
            summary.skipped_duplicates += 1;
            continue;
        }
        let duplicate = existing.iter().any(|record| {
            record.content == proposal.content
                && record.scope == proposal.scope
                && record.sources.iter().any(|source| {
                    proposal
                        .sources
                        .iter()
                        .any(|candidate| match (source, candidate) {
                            (
                                SourceRef::Feedback { feedback_id: left },
                                SourceRef::Feedback { feedback_id: right },
                            ) => left == right,
                            _ => false,
                        })
                })
        });
        if duplicate {
            summary.skipped_duplicates += 1;
            continue;
        }
        store
            .create_candidate(ExperienceDraft {
                content: proposal.content.clone(),
                scope: proposal.scope.clone(),
                sources: proposal.sources.clone(),
            })
            .await?;
        summary.created += 1;
    }
    Ok(summary)
}

/// Convenience: extract then propose in one call.
pub async fn extract_and_propose(
    store: &dyn ExperienceStore,
    extractor: &dyn CandidateExtractor,
    source: &CandidateSource<'_>,
) -> Result<CandidateImportSummary, ExperienceError> {
    let proposals = extractor.extract(source);
    propose_candidates(store, &proposals).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FeedbackKind, FeedbackRecord, FeedbackTarget, MemoryExperienceStore};
    use serde_json::json;
    use std::sync::Arc;

    fn feedback(id: &str, kind: FeedbackKind, payload: serde_json::Value) -> FeedbackRecord {
        FeedbackRecord::new(
            id,
            FeedbackTarget::Run {
                run_id: "run-1".to_string(),
            },
            kind,
            payload,
            "test",
        )
    }

    #[tokio::test]
    async fn extracts_corrections_and_skips_accepts() {
        let store = Arc::new(MemoryExperienceStore::new());
        let feedback = vec![
            feedback(
                "fb-1",
                FeedbackKind::Comment,
                json!({"text": "keep Rust 1.85"}),
            ),
            feedback("fb-2", FeedbackKind::Accept, json!({"text": "looks good"})),
            feedback("fb-3", FeedbackKind::Reject, json!({})),
        ];
        let scope = ExperienceScope {
            project: Some("checkout".to_string()),
            ..Default::default()
        };
        let source = CandidateSource {
            run_id: "run-1",
            scope: &scope,
            feedback: &feedback,
        };
        let summary = extract_and_propose(store.as_ref(), &FeedbackCandidateExtractor, &source)
            .await
            .unwrap();
        assert_eq!(summary.created, 1);
        let all = store.list_all().await.unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].content, "keep Rust 1.85");
    }

    #[tokio::test]
    async fn feedback_from_another_run_is_not_attributed_to_the_requested_run() {
        let store = Arc::new(MemoryExperienceStore::new());
        let mut foreign = feedback(
            "fb-other",
            FeedbackKind::Comment,
            json!({"text": "belongs to another run"}),
        );
        foreign.target = FeedbackTarget::Run {
            run_id: "run-2".to_string(),
        };
        let feedback = vec![foreign];
        let scope = ExperienceScope::default();
        let source = CandidateSource {
            run_id: "run-1",
            scope: &scope,
            feedback: &feedback,
        };
        let summary = extract_and_propose(store.as_ref(), &FeedbackCandidateExtractor, &source)
            .await
            .unwrap();
        assert_eq!(summary.created, 0);
        assert!(store.list_all().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn repeated_extraction_skips_duplicates() {
        let store = Arc::new(MemoryExperienceStore::new());
        let feedback = vec![
            feedback(
                "fb-1",
                FeedbackKind::Comment,
                json!({"text": "keep Rust 1.85"}),
            ),
            feedback(
                "fb-1",
                FeedbackKind::Comment,
                json!({"text": "keep Rust 1.85"}),
            ),
        ];
        let scope = ExperienceScope::default();
        let source = CandidateSource {
            run_id: "run-1",
            scope: &scope,
            feedback: &feedback,
        };
        let first = extract_and_propose(store.as_ref(), &FeedbackCandidateExtractor, &source)
            .await
            .unwrap();
        assert_eq!(first.created, 1);
        assert_eq!(first.skipped_duplicates, 1);
        let second = extract_and_propose(store.as_ref(), &FeedbackCandidateExtractor, &source)
            .await
            .unwrap();
        assert_eq!(second.created, 0);
        assert_eq!(second.skipped_duplicates, 2);
        assert_eq!(store.list_all().await.unwrap().len(), 1);
    }
}
