//! Explicit, host-authorized experience sharing (0.36.0, opt-in).
//!
//! The framework does not authenticate teams. The host supplies an authorizer
//! and the exact scopes; sharing defaults to denied. Exported records are
//! active and in the authorized scope. Imported records become **candidates**
//! in the recipient scope, never active, so the recipient must validate and
//! activate them through the normal lifecycle.

use crate::{
    ExperienceDraft, ExperienceError, ExperienceRecord, ExperienceScope, ExperienceState,
    ExperienceStore, ShareRevocationKey, SourceRef,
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
    let records = active_in_scope(store, scope, authorizer).await?;
    let mut identity = String::new();
    for record in &records {
        identity.push_str(&format!(
            "{}:{}:{};",
            record.id, record.version, record.revision
        ));
    }
    let share_id = format!("share-{}", share_hash(&identity));
    export_shared_jsonl_with_id(store, scope, authorizer, &share_id).await
}

/// Exports with a caller-chosen share id.
///
/// Every line carries the origin as
/// `share:<share_id>:<experience_id>:v<version>:r<revision>`, which lets the
/// recipient apply a revocation list later. The id is the only handle the
/// source has over copies it handed out; files copied outside the framework
/// cannot be recalled.
pub async fn export_shared_jsonl_with_id(
    store: &dyn ExperienceStore,
    scope: &ExperienceScope,
    authorizer: &dyn ShareAuthorizer,
    share_id: &str,
) -> Result<String, ShareError> {
    if share_id.trim().is_empty() || share_id.contains(['\n', '\r', ':']) {
        return Err(ShareError::InvalidInput(
            "share id must be non-empty, single-line, and contain no ':'".to_string(),
        ));
    }
    let mut output = String::new();
    for mut record in active_in_scope(store, scope, authorizer).await? {
        record.sources.push(SourceRef::External {
            reference: share_reference(share_id, &record),
        });
        let line = serde_json::to_string(&record)
            .map_err(|error| ShareError::InvalidInput(error.to_string()))?;
        output.push_str(&line);
        output.push('\n');
    }
    Ok(output)
}

async fn active_in_scope(
    store: &dyn ExperienceStore,
    scope: &ExperienceScope,
    authorizer: &dyn ShareAuthorizer,
) -> Result<Vec<ExperienceRecord>, ShareError> {
    if !authorizer.authorize(ShareAction::Export, scope) {
        return Err(ShareError::Unauthorized {
            action: ShareAction::Export,
            scope: scope.clone(),
        });
    }
    Ok(store
        .list_all()
        .await?
        .into_iter()
        .filter(|record| record.state == ExperienceState::Active && record.scope.matches(scope))
        .collect())
}

fn share_reference_parts(reference: &str) -> Option<(&str, &str, u64)> {
    let rest = reference.strip_prefix("share:")?;
    let (share_id, rest) = rest.split_once(':')?;
    let (experience_id, version) = rest.rsplit_once(":v")?;
    let version = version.split(':').next()?.parse().ok()?;
    Some((share_id, experience_id, version))
}

fn share_reference(share_id: &str, record: &ExperienceRecord) -> String {
    format!(
        "share:{share_id}:{}:v{}:r{}",
        record.id, record.version, record.revision
    )
}

/// One revocation tombstone for a previously exported record.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ShareRevocation {
    /// Share id used at export time.
    pub share_id: String,
    /// Experience id.
    pub experience_id: String,
    /// Experience version.
    pub version: u64,
    /// Revocation time (Unix ms).
    pub revoked_at_ms: u64,
}

/// Serializes revocations for records previously exported under `share_id`.
pub fn export_shared_revocations(
    share_id: &str,
    records: &[ExperienceRecord],
) -> Result<String, ShareError> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or_default();
    let mut output = String::new();
    for record in records {
        let line = serde_json::to_string(&ShareRevocation {
            share_id: share_id.to_string(),
            experience_id: record.id.clone(),
            version: record.version,
            revoked_at_ms: now,
        })
        .map_err(|error| ShareError::InvalidInput(error.to_string()))?;
        output.push_str(&line);
        output.push('\n');
    }
    Ok(output)
}

/// Result of applying a revocation list to imported copies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShareRevocationSummary {
    /// Imported records revoked by this call.
    pub revoked: usize,
    /// Tombstones with no matching copy in the recipient scope.
    pub not_found: usize,
}

/// Revokes imported copies that match a source revocation list.
///
/// Matching uses the share id plus experience id/version carried by the
/// export. Copies already moved outside the framework are unaffected; this is
/// the documented limit of revocation, not a distributed guarantee.
pub async fn apply_shared_revocations(
    store: &dyn ExperienceStore,
    jsonl: &str,
    recipient_scope: &ExperienceScope,
    authorizer: &dyn ShareAuthorizer,
) -> Result<ShareRevocationSummary, ShareError> {
    if !authorizer.authorize(ShareAction::Import, recipient_scope) {
        return Err(ShareError::Unauthorized {
            action: ShareAction::Import,
            scope: recipient_scope.clone(),
        });
    }
    let mut keys = Vec::new();
    for (index, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let revocation: ShareRevocation = serde_json::from_str(line)
            .map_err(|error| ShareError::InvalidInput(format!("line {}: {error}", index + 1)))?;
        keys.push(ShareRevocationKey {
            share_id: revocation.share_id,
            experience_id: revocation.experience_id,
            version: revocation.version,
        });
    }
    // One store operation: write every marker and scan existing copies under
    // the same concurrency boundary used by import.
    let matched = store
        .apply_share_revocations(&keys, recipient_scope)
        .await?;
    Ok(ShareRevocationSummary {
        revoked: matched.iter().filter(|hit| **hit).count(),
        not_found: matched.iter().filter(|hit| !**hit).count(),
    })
}

/// Result of importing shared records.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShareImportSummary {
    /// New candidate records.
    pub created: usize,
    /// Records already present with the same content and origin.
    pub skipped_duplicates: usize,
    /// Records refused because a revocation marker arrived first.
    pub skipped_revoked: usize,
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
        // Forwarded records can carry several share sources (A→B→C). Every
        // inherited source is checked, so a revocation of any hop blocks the
        // import instead of only the first one.
        let share_refs: Vec<String> = shared
            .sources
            .iter()
            .filter_map(|source| match source {
                SourceRef::External { reference } if reference.starts_with("share:") => {
                    Some(reference.clone())
                }
                _ => None,
            })
            .collect();
        let revocations: Vec<ShareRevocationKey> = share_refs
            .iter()
            .filter_map(|reference| share_reference_parts(reference))
            .map(|(share_id, experience_id, version)| ShareRevocationKey {
                share_id: share_id.to_string(),
                experience_id: experience_id.to_string(),
                version,
            })
            .collect();
        let origin = share_refs.first().cloned().unwrap_or_else(|| {
            format!(
                "shared:{}:{}:v{}",
                scope_label(&shared.scope),
                shared.id,
                shared.version
            )
        });
        let duplicate = existing.iter().any(|record| {
            record.content == shared.content
                && record.scope.matches(recipient_scope)
                && record.sources.iter().any(|source| match source {
                    SourceRef::External { reference } => {
                        // Match any inherited share source; fall back to the
                        // legacy `shared:` origin when the payload has none.
                        share_refs.contains(reference) || reference == &origin
                    }
                    _ => false,
                })
        }) || !seen.insert(origin.clone());
        if duplicate {
            summary.skipped_duplicates += 1;
            continue;
        }
        let mut sources = shared.sources.clone();
        if !sources.iter().any(
            |source| matches!(source, SourceRef::External { reference } if reference == &origin),
        ) {
            sources.push(SourceRef::External { reference: origin });
        }
        // Check-and-create is one store operation, so a concurrent revocation
        // either sees this copy or this copy sees its marker.
        let created = store
            .import_shared_candidate(
                &revocations,
                ExperienceDraft {
                    content: shared.content,
                    scope: recipient_scope.clone(),
                    sources,
                },
            )
            .await?;
        if created.is_some() {
            summary.created += 1;
        } else {
            summary.skipped_revoked += 1;
        }
    }
    Ok(summary)
}

/// Stable FNV-1a fingerprint for the default share id.
fn share_hash(text: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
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
    async fn a_revocation_list_revokes_only_matching_imported_copies() {
        let source = MemoryExperienceStore::new();
        active(&source, "team-a", "shared rule").await;
        let records = source.list_all().await.unwrap();
        let jsonl = export_shared_jsonl_with_id(&source, &scope("team-a"), &AllowAll, "share-1")
            .await
            .unwrap();
        let recipient = MemoryExperienceStore::new();
        import_shared_jsonl(&recipient, &jsonl, &scope("team-b"), &AllowAll)
            .await
            .unwrap();

        let other = MemoryExperienceStore::new();
        active(&other, "team-a", "other rule").await;
        let other_jsonl =
            export_shared_jsonl_with_id(&other, &scope("team-a"), &AllowAll, "share-2")
                .await
                .unwrap();
        import_shared_jsonl(&recipient, &other_jsonl, &scope("team-b"), &AllowAll)
            .await
            .unwrap();

        let revocations = export_shared_revocations("share-1", &records).unwrap();
        let summary =
            apply_shared_revocations(&recipient, &revocations, &scope("team-b"), &AllowAll)
                .await
                .unwrap();
        assert_eq!(summary.revoked, 1);
        assert_eq!(summary.not_found, 0);
        let stored = recipient.list_all().await.unwrap();
        let revoked: Vec<_> = stored
            .iter()
            .filter(|record| record.state == ExperienceState::Revoked)
            .collect();
        assert_eq!(revoked.len(), 1);
        assert!(revoked[0].content.contains("shared rule"));
        assert!(stored
            .iter()
            .any(|record| record.content.contains("other rule")
                && record.state == ExperienceState::Candidate));

        let again = apply_shared_revocations(&recipient, &revocations, &scope("team-b"), &AllowAll)
            .await
            .unwrap();
        assert_eq!(again.revoked, 0);
        assert_eq!(again.not_found, 1);
    }

    #[tokio::test]
    async fn a_revocation_that_arrives_before_the_copy_blocks_later_import() {
        let source = MemoryExperienceStore::new();
        active(&source, "team-a", "shared rule").await;
        let records = source.list_all().await.unwrap();
        let jsonl = export_shared_jsonl_with_id(&source, &scope("team-a"), &AllowAll, "share-9")
            .await
            .unwrap();
        let recipient = MemoryExperienceStore::new();
        let revocations = export_shared_revocations("share-9", &records).unwrap();
        let applied =
            apply_shared_revocations(&recipient, &revocations, &scope("team-b"), &AllowAll)
                .await
                .unwrap();
        assert_eq!(applied.revoked, 0);
        assert_eq!(applied.not_found, 1);

        let summary = import_shared_jsonl(&recipient, &jsonl, &scope("team-b"), &AllowAll)
            .await
            .unwrap();
        assert_eq!(summary.created, 0);
        assert_eq!(summary.skipped_revoked, 1);
        assert!(recipient.list_all().await.unwrap().is_empty());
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
