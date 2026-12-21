//! Explicit, host-authorized experience sharing (0.36.0, opt-in).
//!
//! The framework does not authenticate teams. The host supplies an authorizer
//! and the exact scopes; sharing defaults to denied. Exported records are
//! active and in the authorized scope. Imported records become **candidates**
//! in the recipient scope, never active, so the recipient must validate and
//! activate them through the normal lifecycle.

use crate::{
    ExperienceDraft, ExperienceError, ExperienceRecord, ExperienceScope, ExperienceState,
    ExperienceStore, SourceRef,
};

/// Sharing direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareAction {
    /// Publish records out of a scope.
    Export,
    /// Accept records into a scope.
    Import,
}

/// Host-provided authorization. Return `false` to deny.
pub trait ShareAuthorizer: Send + Sync {
    /// Checks whether the caller may perform `action` for `scope`.
    fn authorize(&self, action: ShareAction, scope: &ExperienceScope) -> bool;
}

/// Default policy: deny everything.
#[derive(Debug, Default, Clone, Copy)]
pub struct DenyAll;

impl ShareAuthorizer for DenyAll {
    fn authorize(&self, _: ShareAction, _: &ExperienceScope) -> bool {
        false
    }
}

/// Sharing failure.
#[derive(Debug, thiserror::Error)]
pub enum ShareError {
    /// The host did not authorize the action.
    #[error("experience sharing denied for {action:?} in scope {scope:?}")]
    Unauthorized {
        /// Attempted action.
        action: ShareAction,
        /// Scope involved.
        scope: ExperienceScope,
    },
    /// Backend failure.
    #[error("experience sharing backend: {0}")]
    Backend(String),
    /// Malformed JSONL.
    #[error("experience sharing input: {0}")]
    InvalidInput(String),
}

impl From<ExperienceError> for ShareError {
    fn from(error: ExperienceError) -> Self {
        Self::Backend(error.to_string())
    }
}

/// Serializes active records from `scope` as JSONL.
///
/// Candidate, validated-but-not-active, revoked and invalidated records are
/// not shared.
pub async fn export_shared_jsonl(
    store: &dyn ExperienceStore,
    scope: &ExperienceScope,
    authorizer: &dyn ShareAuthorizer,
) -> Result<String, ShareError> {
    if !authorizer.authorize(ShareAction::Export, scope) {
        return Err(ShareError::Unauthorized {
            action: ShareAction::Export,
            scope: scope.clone(),
        });
    }
    let mut output = String::new();
    for record in store.list_all().await? {
        if record.state != ExperienceState::Active || !record.scope.matches(scope) {
            continue;
        }
        let line = serde_json::to_string(&record)
            .map_err(|error| ShareError::InvalidInput(error.to_string()))?;
        output.push_str(&line);
        output.push('\n');
    }
    Ok(output)
}

/// Result of importing shared records.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShareImportSummary {
    /// New candidate records.
    pub created: usize,
    /// Records already present with the same content and origin.
    pub skipped_duplicates: usize,
}

/// Imports shared JSONL as candidates in `recipient_scope`.
///
/// Each candidate keeps the original sources and adds an `External` source
/// that names the origin scope and record version. Re-importing the same
/// payload is skipped by content + origin.
pub async fn import_shared_jsonl(
    store: &dyn ExperienceStore,
    jsonl: &str,
    recipient_scope: &ExperienceScope,
    authorizer: &dyn ShareAuthorizer,
) -> Result<ShareImportSummary, ShareError> {
    if !authorizer.authorize(ShareAction::Import, recipient_scope) {
        return Err(ShareError::Unauthorized {
            action: ShareAction::Import,
            scope: recipient_scope.clone(),
        });
    }
    let existing = store.list_all().await?;
    let mut seen = std::collections::HashSet::new();
    let mut summary = ShareImportSummary::default();
    for (index, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let shared: ExperienceRecord = serde_json::from_str(line)
            .map_err(|error| ShareError::InvalidInput(format!("line {}: {error}", index + 1)))?;
        let origin = format!(
            "shared:{}:{}:v{}",
            scope_label(&shared.scope),
            shared.id,
            shared.version
        );
        let duplicate = existing.iter().any(|record| {
            record.content == shared.content
                && record.scope.matches(recipient_scope)
                && record.sources.iter().any(|source| {
                    matches!(source, SourceRef::External { reference } if reference == &origin)
                })
        }) || !seen.insert(origin.clone());
        if duplicate {
            summary.skipped_duplicates += 1;
            continue;
        }
        let mut sources = shared.sources.clone();
        sources.push(SourceRef::External { reference: origin });
        store
            .create_candidate(ExperienceDraft {
                content: shared.content,
                scope: recipient_scope.clone(),
                sources,
            })
            .await?;
        summary.created += 1;
    }
    Ok(summary)
}

fn scope_label(scope: &ExperienceScope) -> String {
    serde_json::to_string(scope).unwrap_or_else(|_| "unknown".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EvidenceRef, MemoryExperienceStore};

    struct AllowAll;

    impl ShareAuthorizer for AllowAll {
        fn authorize(&self, _: ShareAction, _: &ExperienceScope) -> bool {
            true
        }
    }

    fn scope(project: &str) -> ExperienceScope {
        ExperienceScope {
            project: Some(project.to_string()),
            ..Default::default()
        }
    }

    async fn active(store: &MemoryExperienceStore, project: &str, content: &str) {
        let candidate = store
            .create_candidate(ExperienceDraft {
                content: content.to_string(),
                scope: scope(project),
                sources: vec![SourceRef::Run {
                    run_id: "run-1".to_string(),
                }],
            })
            .await
            .unwrap();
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
        store
            .activate(&candidate.id, candidate.version, validated.revision)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn sharing_is_denied_by_default() {
        let store = MemoryExperienceStore::new();
        active(&store, "team-a", "rule").await;
        let error = export_shared_jsonl(&store, &scope("team-a"), &DenyAll)
            .await
            .unwrap_err();
        assert!(matches!(error, ShareError::Unauthorized { .. }));
    }

    #[tokio::test]
    async fn export_is_active_and_scope_exact() {
        let store = MemoryExperienceStore::new();
        active(&store, "team-a", "shared rule").await;
        active(&store, "team-b", "other rule").await;
        let candidate = store
            .create_candidate(ExperienceDraft {
                content: "not yet validated".to_string(),
                scope: scope("team-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        assert_eq!(candidate.state, ExperienceState::Candidate);
        let jsonl = export_shared_jsonl(&store, &scope("team-a"), &AllowAll)
            .await
            .unwrap();
        assert_eq!(jsonl.lines().count(), 1);
        assert!(jsonl.contains("shared rule"));
        assert!(!jsonl.contains("other rule"));
        assert!(!jsonl.contains("not yet validated"));
    }

    #[tokio::test]
    async fn import_creates_candidates_and_skips_duplicates() {
        let source = MemoryExperienceStore::new();
        active(&source, "team-a", "shared rule").await;
        let jsonl = export_shared_jsonl(&source, &scope("team-a"), &AllowAll)
            .await
            .unwrap();

        let recipient = MemoryExperienceStore::new();
        let duplicated = format!("{jsonl}{jsonl}");
        let summary = import_shared_jsonl(&recipient, &duplicated, &scope("team-b"), &AllowAll)
            .await
            .unwrap();
        assert_eq!(summary.created, 1);
        assert_eq!(summary.skipped_duplicates, 1);
        let imported = recipient.list_all().await.unwrap();
        assert_eq!(imported.len(), 1);
        assert_eq!(imported[0].state, ExperienceState::Candidate);
        assert_eq!(imported[0].scope, scope("team-b"));
        assert!(imported[0]
            .sources
            .iter()
            .any(|source| matches!(source, SourceRef::External { .. })));

        let second = import_shared_jsonl(&recipient, &jsonl, &scope("team-b"), &AllowAll)
            .await
            .unwrap();
        assert_eq!(second.created, 0);
        assert_eq!(second.skipped_duplicates, 1);
        assert_eq!(recipient.list_all().await.unwrap().len(), 1);
    }
}
