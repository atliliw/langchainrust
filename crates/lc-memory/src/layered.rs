//! Layered memory and offline consolidation (0.37.0 F10).
//!
//! Four layers are modeled separately so each can be audited on its own:
//!
//! 1. authorized run records (searchable source material);
//! 2. high-value notes with citations back to the runs they came from;
//! 3. knowledge entries that carry citations, a state and a verified version;
//! 4. a small injection index assembled under a byte budget.
//!
//! Only `Active` knowledge entries in exactly the requested scope are injected.
//! Revoking a source immediately blocks every derived entry that cites it
//! (including cached injection results). Entries that still have valid citations
//! move to `NeedsReverification` and must be explicitly re-verified before they
//! can be injected again; entries whose citations are all revoked become
//! `Revoked`. Every transition is recorded in an append-only audit log.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Tenant + optional project scope. Entries are only visible to an exact match.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MemoryScope {
    /// Tenant id.
    pub tenant: String,
    /// Optional project id within the tenant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
}

impl MemoryScope {
    /// Creates a tenant-wide scope.
    pub fn tenant(tenant: impl Into<String>) -> Self {
        Self {
            tenant: tenant.into(),
            project: None,
        }
    }

    /// Creates a project scope.
    pub fn project(tenant: impl Into<String>, project: impl Into<String>) -> Self {
        Self {
            tenant: tenant.into(),
            project: Some(project.into()),
        }
    }

    /// Exact scope equality (no cross-tenant or cross-project recall).
    pub fn visible_to(&self, viewer: &Self) -> bool {
        self.tenant == viewer.tenant && self.project == viewer.project
    }
}

/// An authorized run record that can be searched and consolidated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRecord {
    /// Run id (also the source id for citations).
    pub run_id: String,
    /// Scope that owns the record.
    pub scope: MemoryScope,
    /// Optional topic key used to detect conflicting consolidation inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    /// Monotonic content version.
    pub version: u64,
    /// Record content.
    pub content: String,
    /// Whether the host authorized this record for consolidation.
    pub authorized: bool,
    /// Last update time (Unix ms).
    #[serde(default)]
    pub updated_at_ms: u64,
}

/// Citation back to an original source record.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MemoryCitation {
    /// Source id (run id or note id).
    pub source_id: String,
    /// Source content version cited.
    pub source_version: u64,
    /// Optional quoted excerpt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quote: Option<String>,
}

/// A high-value note with citations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryNote {
    /// Note id.
    pub id: String,
    /// Scope that owns the note.
    pub scope: MemoryScope,
    /// Note text.
    pub text: String,
    /// Citations supporting the note.
    pub citations: Vec<MemoryCitation>,
    /// Note version.
    pub version: u64,
    /// Whether the note was revoked.
    #[serde(default)]
    pub revoked: bool,
    /// Set when some citations were revoked: the note text may still contain
    /// content from revoked sources and must be re-reviewed via
    /// [`LayeredMemory::reverify_note`] before it can be promoted or injected.
    #[serde(default)]
    pub review_required: bool,
}

/// Lifecycle state of a knowledge entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryState {
    /// Proposed, not verified; never injected.
    Candidate,
    /// Verified and available for injection.
    Active,
    /// A cited source was revoked but other citations remain; must be re-verified.
    NeedsReverification,
    /// All citations were revoked; must never be injected.
    Revoked,
}

/// A knowledge entry derived from notes/records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnowledgeEntry {
    /// Entry id.
    pub id: String,
    /// Scope that owns the entry.
    pub scope: MemoryScope,
    /// Optional topic key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    /// Short title.
    pub title: String,
    /// Entry body.
    pub body: String,
    /// Citations supporting the entry.
    pub citations: Vec<MemoryCitation>,
    /// Optional conflict note: sources that disagree about the same topic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conflict: Option<String>,
    /// Current lifecycle state.
    pub state: EntryState,
    /// Entry version, incremented on every verified change.
    pub version: u64,
    /// Version of the evidence that was last explicitly verified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_evidence_version: Option<u64>,
    /// Verifier version recorded on the last verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<String>,
}

/// One injected memory item with traceable citations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectedEntry {
    /// Entry id.
    pub entry_id: String,
    /// Entry version injected.
    pub version: u64,
    /// Rendered text.
    pub text: String,
    /// Citations for tracing the item back to original runs.
    pub citations: Vec<MemoryCitation>,
}

/// Result of an injection request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectionResult {
    /// Items that fit the byte budget, in deterministic order.
    pub items: Vec<InjectedEntry>,
    /// Entry ids skipped because they did not fit the remaining budget.
    pub skipped_over_budget: Vec<String>,
    /// Total bytes used by injected items.
    pub used_bytes: usize,
}

/// Summary of one offline consolidation batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationSummary {
    /// Batch id (idempotency key).
    pub batch_id: String,
    /// New candidate entries created.
    pub created: usize,
    /// Existing entries merged with additional citations.
    pub merged: usize,
    /// Runs skipped (already processed, unauthorized or unchanged).
    pub skipped: usize,
    /// Entries marked with a topic conflict.
    pub conflicts_marked: usize,
}

/// Audit event kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AuditKind {
    /// A consolidation batch ran.
    Consolidated {
        /// Batch id.
        batch_id: String,
    },
    /// A note was recorded.
    NoteAdded {
        /// Note id.
        note_id: String,
    },
    /// An entry was explicitly verified and activated.
    EntryActivated {
        /// Entry id.
        entry_id: String,
    },
    /// An entry was re-verified after revocation of some citations.
    EntryReverified {
        /// Entry id.
        entry_id: String,
    },
    /// A source was revoked.
    SourceRevoked {
        /// Revoked source id (run id or note id).
        source_id: String,
    },
}

/// Append-only audit record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditRecord {
    /// Monotonic sequence number.
    pub seq: u64,
    /// What happened.
    pub event: AuditKind,
}

/// Errors returned by layered memory operations.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LayeredMemoryError {
    /// The entry does not exist.
    #[error("knowledge entry '{0}' does not exist")]
    EntryNotFound(String),
    /// The entry cannot transition from its current state.
    #[error("entry '{id}' cannot {action} from state {state:?}")]
    InvalidTransition {
        /// Entry id.
        id: String,
        /// Attempted action.
        action: &'static str,
        /// Current state.
        state: EntryState,
    },
    /// A source has no remaining valid evidence to verify.
    #[error("entry '{0}' has no valid citations left; re-verification is impossible")]
    NoValidEvidence(String),
    /// A note does not exist.
    #[error("note '{0}' does not exist")]
    NoteNotFound(String),
    /// A run record was replaced with different content at the same version.
    #[error(
        "run '{run_id}' version {version} already exists with different content; bump the version"
    )]
    RunVersionConflict {
        /// Run id.
        run_id: String,
        /// Conflicting version.
        version: u64,
    },
}

#[derive(Debug, Clone)]
struct InjectionCache {
    scope: MemoryScope,
    query: String,
    budget_bytes: usize,
    result: InjectionResult,
}

/// Layered memory store with offline consolidation and revocation propagation.
#[derive(Debug, Default, Clone)]
pub struct LayeredMemory {
    runs: BTreeMap<String, RunRecord>,
    notes: BTreeMap<String, MemoryNote>,
    entries: BTreeMap<String, KnowledgeEntry>,
    revoked_sources: BTreeSet<String>,
    processed_versions: BTreeMap<String, u64>,
    processed_batches: BTreeSet<String>,
    audit: Vec<AuditRecord>,
    cache: Option<InjectionCache>,
    next_id: u64,
}

impl LayeredMemory {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    fn next_id(&mut self, prefix: &str) -> String {
        self.next_id += 1;
        format!("{prefix}-{}", self.next_id)
    }

    fn record_audit(&mut self, event: AuditKind) {
        let seq = self.audit.len() as u64 + 1;
        self.audit.push(AuditRecord { seq, event });
    }

    fn invalidate_cache(&mut self) {
        self.cache = None;
    }

    /// Returns the append-only audit log.
    pub fn audit_log(&self) -> &[AuditRecord] {
        &self.audit
    }

    /// Adds or replaces an authorized run record.
    ///
    /// Replacing a record invalidates active knowledge entries that cite it:
    /// they must be re-consolidated and re-verified before they can be injected
    /// again. Stale entries never silently survive a newer source version.
    ///
    /// **Warning:** a same-version record whose content differs is rejected and
    /// silently ignored by this convenience method (the old record is kept).
    /// Callers that must observe conflicts should use [`Self::try_put_run`],
    /// which returns [`LayeredMemoryError::RunVersionConflict`].
    pub fn put_run(&mut self, record: RunRecord) {
        // Older versions are ignored and same-version content conflicts are
        // rejected (content changes must bump the version). Use
        // [`Self::try_put_run`] to observe the conflict explicitly.
        let _ = self.try_put_run(record);
    }

    /// Adds or replaces a run record, reporting same-version content conflicts.
    pub fn try_put_run(&mut self, record: RunRecord) -> Result<(), LayeredMemoryError> {
        if let Some(existing) = self.runs.get(&record.run_id) {
            // Never let an older version downgrade the stored source.
            if existing.version > record.version {
                return Ok(());
            }
            if existing == &record {
                self.invalidate_cache();
                return Ok(());
            }
            if existing.version == record.version {
                return Err(LayeredMemoryError::RunVersionConflict {
                    run_id: record.run_id,
                    version: record.version,
                });
            }
        }
        self.runs.insert(record.run_id.clone(), record.clone());
        // Notes citing the updated run must be reviewed: refresh their citation
        // version, mark them review_required and bump their version so derived
        // entries can be re-verified through the note path.
        let mut note_versions: BTreeMap<String, u64> = BTreeMap::new();
        for (note_id, note) in self.notes.iter_mut() {
            if note.revoked || self.revoked_sources.contains(note_id) {
                continue;
            }
            let mut cited = false;
            for citation in &mut note.citations {
                if citation.source_id == record.run_id {
                    citation.source_version = record.version;
                    cited = true;
                }
            }
            if cited {
                note.version += 1;
                note.review_required = true;
                note_versions.insert(note_id.clone(), note.version);
            }
        }
        for entry in self.entries.values_mut() {
            if entry.state == EntryState::Revoked {
                continue;
            }
            let mut affected = false;
            for citation in &mut entry.citations {
                if citation.source_id == record.run_id {
                    affected = true;
                } else if let Some(version) = note_versions.get(&citation.source_id) {
                    citation.source_version = *version;
                    affected = true;
                }
            }
            if affected {
                entry.state = EntryState::NeedsReverification;
                entry.version += 1;
            }
        }
        self.invalidate_cache();
        Ok(())
    }

    /// Records a high-value note with citations. Identical text in the same
    /// scope merges citations into the existing note instead of duplicating it.
    pub fn add_note(
        &mut self,
        scope: MemoryScope,
        text: impl Into<String>,
        citations: Vec<MemoryCitation>,
    ) -> Result<String, LayeredMemoryError> {
        let text = text.into();
        let normalized = normalize(&text);
        if !citations.iter().all(|citation| {
            citation_source_current(
                &self.runs,
                &self.notes,
                &self.revoked_sources,
                &scope,
                citation,
                0,
            )
        }) {
            return Err(LayeredMemoryError::InvalidTransition {
                id: "note".to_string(),
                action: "add a note with invalid or out-of-scope citations",
                state: EntryState::Revoked,
            });
        }
        let (id, changed_existing) = if let Some(existing) = self.notes.values_mut().find(|note| {
            !note.revoked && note.scope == scope && normalize(&note.text) == normalized
        }) {
            existing.citations = merge_citations(existing.citations.clone(), citations);
            existing.version += 1;
            (existing.id.clone(), true)
        } else {
            let id = self.next_id("note");
            let note = MemoryNote {
                id: id.clone(),
                scope,
                text,
                citations,
                version: 1,
                revoked: false,
                review_required: false,
            };
            self.notes.insert(id.clone(), note);
            self.record_audit(AuditKind::NoteAdded {
                note_id: id.clone(),
            });
            (id, false)
        };
        if changed_existing {
            let note_version = self.notes.get(&id).map(|note| note.version).unwrap_or(0);
            for entry in self.entries.values_mut() {
                let mut cited = false;
                for citation in &mut entry.citations {
                    if citation.source_id == id {
                        citation.source_version = note_version;
                        cited = true;
                    }
                }
                if cited {
                    if matches!(entry.state, EntryState::Active | EntryState::Candidate) {
                        entry.state = EntryState::NeedsReverification;
                    }
                    entry.version += 1;
                }
            }
        }
        self.invalidate_cache();
        Ok(id)
    }

    /// Searches authorized run records in exactly `scope`.
    pub fn search_runs(&self, scope: &MemoryScope, query: &str, limit: usize) -> Vec<&RunRecord> {
        let tokens = query_tokens(query);
        let mut hits: Vec<(&RunRecord, usize)> = self
            .runs
            .values()
            .filter(|record| {
                record.authorized
                    && !self.revoked_sources.contains(&record.run_id)
                    && record.scope.visible_to(scope)
            })
            .filter_map(|record| {
                let score = lexical_score(&record.content, &tokens);
                (score > 0).then_some((record, score))
            })
            .collect();
        hits.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.0.version.cmp(&a.0.version))
                .then_with(|| a.0.run_id.cmp(&b.0.run_id))
        });
        hits.into_iter()
            .take(limit)
            .map(|(record, _)| record)
            .collect()
    }

    /// Runs an offline consolidation batch over authorized run records.
    ///
    /// The batch is idempotent: re-running the same `batch_id` is a no-op, and
    /// records whose `(run_id, version)` was already processed are skipped.
    /// Records with the same scope and topic are merged into one candidate when
    /// their normalized content agrees; conflicting content is marked with a
    /// conflict note and stays a non-injectable candidate.
    pub fn consolidate(
        &mut self,
        batch_id: impl Into<String>,
        records: &[RunRecord],
    ) -> ConsolidationSummary {
        let batch_id = batch_id.into();
        if self.processed_batches.contains(&batch_id) {
            return ConsolidationSummary {
                batch_id,
                created: 0,
                merged: 0,
                skipped: records.len(),
                conflicts_marked: 0,
            };
        }
        let mut summary = ConsolidationSummary {
            batch_id: batch_id.clone(),
            created: 0,
            merged: 0,
            skipped: 0,
            conflicts_marked: 0,
        };
        // Group eligible records by (scope, topic) for conflict detection.
        let mut by_topic: BTreeMap<(MemoryScope, String), Vec<&RunRecord>> = BTreeMap::new();
        let mut without_topic: Vec<&RunRecord> = Vec::new();
        // Resolve each source once. A skipped or conflicting record must never
        // overwrite the evidence used by active entries in the commit phase.
        let mut latest: BTreeMap<&str, (usize, bool)> = BTreeMap::new();
        for (index, record) in records.iter().enumerate() {
            if !record.authorized || self.revoked_sources.contains(&record.run_id) {
                continue;
            }
            let already = self
                .processed_versions
                .get(&record.run_id)
                .is_some_and(|version| *version >= record.version);
            if already
                || self.runs.get(&record.run_id).is_some_and(|old| {
                    old.scope != record.scope
                        || old.version > record.version
                        || (old.version == record.version && old != record)
                })
            {
                continue;
            }
            let (best, conflict) = latest.entry(&record.run_id).or_insert((index, false));
            if record.version > records[*best].version {
                *best = index;
                *conflict = false;
            } else if record.version == records[*best].version && record != &records[*best] {
                *conflict = true;
            }
        }
        for (index, record) in records.iter().enumerate() {
            if latest.get(record.run_id.as_str()) != Some(&(index, false)) {
                summary.skipped += 1;
                continue;
            }
            // Refresh dependent notes before merging their new source version.
            if self.try_put_run(record.clone()).is_err() {
                summary.skipped += 1;
                continue;
            }
            self.processed_versions
                .insert(record.run_id.clone(), record.version);
            match &record.topic {
                Some(topic) => by_topic
                    .entry((record.scope.clone(), topic.clone()))
                    .or_default()
                    .push(record),
                None => without_topic.push(record),
            }
        }

        let create = |this: &mut Self,
                      summary: &mut ConsolidationSummary,
                      scope: MemoryScope,
                      topic: Option<String>,
                      candidates: &[&RunRecord]|
         -> Option<String> {
            if candidates.is_empty() {
                return None;
            }
            let mut sorted: Vec<&RunRecord> = candidates.to_vec();
            sorted.sort_by(|a, b| a.run_id.cmp(&b.run_id));
            let distinct: BTreeSet<String> = sorted
                .iter()
                .map(|record| normalize(&record.content))
                .collect();
            let conflict = if distinct.len() > 1 {
                Some(format!(
                    "sources disagree on topic '{}': {}",
                    topic.as_deref().unwrap_or("<none>"),
                    sorted
                        .iter()
                        .map(|record| record.run_id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            } else {
                None
            };
            let body = if conflict.is_some() {
                // Keep every conflicting variant visible to the reviewer.
                sorted
                    .iter()
                    .map(|record| format!("[{}] {}", record.run_id, record.content.trim()))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                sorted[0].content.trim().to_string()
            };
            let citations = merge_citations(
                Vec::new(),
                sorted
                    .iter()
                    .map(|record| MemoryCitation {
                        source_id: record.run_id.clone(),
                        source_version: record.version,
                        quote: None,
                    })
                    .collect(),
            );
            let title = topic.clone().unwrap_or_else(|| sorted[0].run_id.clone());

            // Merge into an existing entry with the same scope/topic/title.
            // Never drop prior evidence or silently clear an existing conflict.
            if let Some(existing) = this.entries.values_mut().find(|entry| {
                entry.scope == scope && entry.topic == topic && entry.state != EntryState::Revoked
            }) {
                let existing_id = existing.id.clone();
                let existing_sources: BTreeSet<&str> = existing
                    .citations
                    .iter()
                    .map(|citation| citation.source_id.as_str())
                    .collect();
                let incoming_sources: BTreeSet<&str> = citations
                    .iter()
                    .map(|citation| citation.source_id.as_str())
                    .collect();
                let same_source_update = existing_sources == incoming_sources
                    && existing.conflict.is_none()
                    && conflict.is_none();
                existing.citations = merge_citations(existing.citations.clone(), citations);
                existing.version += 1;
                if normalized_equal(&existing.body, &body) {
                    if conflict.is_some() && existing.conflict.is_none() {
                        existing.conflict = conflict.clone();
                        summary.conflicts_marked += 1;
                    }
                } else if same_source_update {
                    // A newer version of the same source supersedes its body.
                    existing.body = body;
                    existing.conflict = None;
                } else {
                    let merged_body = merge_body_lines(&existing.body, &body);
                    let conflict_message = existing
                        .conflict
                        .clone()
                        .or_else(|| conflict.clone())
                        .unwrap_or_else(|| {
                            format!(
                                "sources disagree on existing entry '{existing_id}'; both variants are kept in the body"
                            )
                        });
                    if existing.conflict.is_none() {
                        summary.conflicts_marked += 1;
                    }
                    existing.conflict = Some(conflict_message);
                    existing.body = merged_body;
                }
                existing.state = EntryState::Candidate;
                summary.merged += 1;
                return Some(existing_id);
            }

            if conflict.is_some() {
                summary.conflicts_marked += 1;
            }
            let id = this.next_id("entry");
            this.entries.insert(
                id.clone(),
                KnowledgeEntry {
                    id: id.clone(),
                    scope,
                    topic,
                    title,
                    body,
                    citations,
                    conflict,
                    state: EntryState::Candidate,
                    version: 1,
                    verified_evidence_version: None,
                    verifier: None,
                },
            );
            summary.created += 1;
            Some(id)
        };

        for ((scope, topic), candidates) in &by_topic {
            let _ = create(
                self,
                &mut summary,
                scope.clone(),
                Some(topic.clone()),
                candidates,
            );
        }
        // Records without a topic: refresh an existing same-run entry to the
        // newer version; identical normalized content in the same scope merges
        // into one entry; otherwise each run gets its own entry.
        for record in &without_topic {
            let existing_id = self
                .entries
                .iter()
                .find(|(_, entry)| {
                    entry.scope == record.scope
                        && entry.topic.is_none()
                        && entry.state != EntryState::Revoked
                        && entry
                            .citations
                            .iter()
                            .any(|citation| citation.source_id == record.run_id)
                })
                .map(|(id, _)| id.clone());
            if let Some(id) = existing_id {
                let content = record.content.trim();
                if let Some(entry) = self.entries.get_mut(&id) {
                    let citation_version = entry
                        .citations
                        .iter()
                        .find(|citation| citation.source_id == record.run_id)
                        .map(|citation| citation.source_version)
                        .unwrap_or(0);
                    if citation_version >= record.version {
                        summary.skipped += 1;
                        continue;
                    }
                    for citation in &mut entry.citations {
                        if citation.source_id == record.run_id {
                            citation.source_version = record.version;
                        }
                    }
                    let content_equal = normalized_equal(&entry.body, content);
                    if !content_equal {
                        entry.body = content.to_string();
                        entry.state = EntryState::Candidate;
                    }
                    entry.version += 1;
                    summary.merged += 1;
                }
                continue;
            }
            let merge_id = self
                .entries
                .iter()
                .find(|(_, entry)| {
                    entry.scope == record.scope
                        && entry.topic.is_none()
                        && entry.state != EntryState::Revoked
                        && entry.conflict.is_none()
                        // A promoted note must stay independently reviewable.
                        && entry.citations.iter().all(|c| !self.notes.contains_key(&c.source_id))
                        && normalized_equal(&entry.body, record.content.trim())
                })
                .map(|(id, _)| id.clone());
            if let Some(id) = merge_id {
                if let Some(entry) = self.entries.get_mut(&id) {
                    entry.citations = merge_citations(
                        entry.citations.clone(),
                        vec![MemoryCitation {
                            source_id: record.run_id.clone(),
                            source_version: record.version,
                            quote: None,
                        }],
                    );
                    entry.version += 1;
                    entry.state = EntryState::Candidate;
                    summary.merged += 1;
                }
                continue;
            }
            let title = format!("run:{}", record.run_id);
            let id = self.next_id("entry");
            self.entries.insert(
                id.clone(),
                KnowledgeEntry {
                    id,
                    scope: record.scope.clone(),
                    topic: None,
                    title,
                    body: record.content.trim().to_string(),
                    citations: vec![MemoryCitation {
                        source_id: record.run_id.clone(),
                        source_version: record.version,
                        quote: None,
                    }],
                    conflict: None,
                    state: EntryState::Candidate,
                    version: 1,
                    verified_evidence_version: None,
                    verifier: None,
                },
            );
            summary.created += 1;
        }

        self.processed_batches.insert(batch_id.clone());
        self.record_audit(AuditKind::Consolidated { batch_id });
        self.invalidate_cache();
        summary
    }

    /// Explicitly verifies and activates a candidate entry.
    pub fn activate(
        &mut self,
        entry_id: &str,
        verifier: impl Into<String>,
    ) -> Result<(), LayeredMemoryError> {
        let snapshot = self
            .entries
            .get(entry_id)
            .ok_or_else(|| LayeredMemoryError::EntryNotFound(entry_id.to_string()))?;
        if !self.entry_is_current(snapshot) {
            return Err(LayeredMemoryError::InvalidTransition {
                id: entry_id.to_string(),
                action: "activate an entry with stale citations",
                state: snapshot.state,
            });
        }
        let entry = self
            .entries
            .get_mut(entry_id)
            .ok_or_else(|| LayeredMemoryError::EntryNotFound(entry_id.to_string()))?;
        if entry.conflict.is_some() {
            return Err(LayeredMemoryError::InvalidTransition {
                id: entry_id.to_string(),
                action: "activate a conflicted entry",
                state: entry.state,
            });
        }
        if entry.state != EntryState::Candidate {
            return Err(LayeredMemoryError::InvalidTransition {
                id: entry_id.to_string(),
                action: "activate",
                state: entry.state,
            });
        }
        entry.state = EntryState::Active;
        entry.verifier = Some(verifier.into());
        entry.verified_evidence_version = Some(entry.version);
        self.record_audit(AuditKind::EntryActivated {
            entry_id: entry_id.to_string(),
        });
        self.invalidate_cache();
        Ok(())
    }

    /// Re-verifies an entry in `NeedsReverification` after a partial revocation
    /// or a compatible source update. Only citations whose sources are still
    /// valid and current remain; note citations are refreshed to the note's
    /// current version when the note itself is still valid.
    pub fn reverify(
        &mut self,
        entry_id: &str,
        verifier: impl Into<String>,
    ) -> Result<(), LayeredMemoryError> {
        let snapshot = self
            .entries
            .get(entry_id)
            .cloned()
            .ok_or_else(|| LayeredMemoryError::EntryNotFound(entry_id.to_string()))?;
        if snapshot.state != EntryState::NeedsReverification || snapshot.conflict.is_some() {
            return Err(LayeredMemoryError::InvalidTransition {
                id: entry_id.to_string(),
                action: "reverify",
                state: snapshot.state,
            });
        }
        let revoked = &self.revoked_sources;
        let runs = &self.runs;
        let notes = &self.notes;
        let mut remaining = Vec::new();
        for citation in &snapshot.citations {
            if revoked.contains(&citation.source_id) {
                continue;
            }
            let mut refreshed = citation.clone();
            if let Some(run) = runs.get(&citation.source_id) {
                if run.scope == snapshot.scope
                    && run.authorized
                    && run.version == citation.source_version
                {
                    remaining.push(refreshed);
                }
            } else if let Some(note) = notes.get(&citation.source_id) {
                if note.scope != snapshot.scope || note.revoked || note.citations.is_empty() {
                    continue;
                }
                if !note_citations_valid(runs, notes, revoked, note, 1) {
                    continue;
                }
                refreshed.source_version = note.version;
                remaining.push(refreshed);
            }
        }
        let remaining = merge_citations(Vec::new(), remaining);
        if remaining.is_empty() {
            return Err(LayeredMemoryError::NoValidEvidence(entry_id.to_string()));
        }
        // Older stores may have refreshed only the note version. Never
        // reauthorize the original summary after the host redacted a source.
        let reviewed = remaining.iter().find_map(|c| notes.get(&c.source_id));
        if remaining.len() > 1
            && reviewed.is_some_and(|n| !normalized_equal(&n.text, &snapshot.body))
        {
            return Err(LayeredMemoryError::NoValidEvidence(entry_id.to_string()));
        }
        let entry = self
            .entries
            .get_mut(entry_id)
            .ok_or_else(|| LayeredMemoryError::EntryNotFound(entry_id.to_string()))?;
        entry.citations = remaining;
        if let Some(note) = reviewed {
            entry.body.clone_from(&note.text);
        }
        entry.state = EntryState::Active;
        entry.version += 1;
        entry.verifier = Some(verifier.into());
        entry.verified_evidence_version = Some(entry.version);
        self.record_audit(AuditKind::EntryReverified {
            entry_id: entry_id.to_string(),
        });
        self.invalidate_cache();
        Ok(())
    }

    /// Revokes a source (run id or note id) and propagates the effect to all
    /// derived notes and entries, immediately invalidating cached injections.
    pub fn revoke_source(&mut self, source_id: &str) {
        if !self.revoked_sources.insert(source_id.to_string()) {
            return;
        }
        let mut note_versions: BTreeMap<String, u64> = BTreeMap::new();
        let mut newly_revoked_notes = Vec::new();
        // Revoking a note id directly marks the note itself revoked and clears
        // its citations, not only derived entries.
        if let Some(note) = self.notes.get_mut(source_id) {
            note.revoked = true;
            note.citations.clear();
            note.review_required = true;
            note.version += 1;
            note_versions.insert(source_id.to_string(), note.version);
        }
        for (note_id, note) in self.notes.iter_mut() {
            if !note
                .citations
                .iter()
                .any(|citation| citation.source_id == source_id)
            {
                continue;
            }
            note.citations = note
                .citations
                .iter()
                .filter(|citation| !self.revoked_sources.contains(&citation.source_id))
                .cloned()
                .collect();
            note.version += 1;
            note.review_required = true;
            if note.citations.is_empty() {
                note.revoked = true;
                newly_revoked_notes.push(note_id.clone());
            }
            note_versions.insert(note_id.clone(), note.version);
        }
        for note_id in newly_revoked_notes {
            self.revoked_sources.insert(note_id);
        }
        for entry in self.entries.values_mut() {
            let affected = entry.citations.iter().any(|citation| {
                citation.source_id == source_id
                    || note_versions.contains_key(&citation.source_id)
                    || self.revoked_sources.contains(&citation.source_id)
            });
            if !affected {
                continue;
            }
            let mut remaining = Vec::new();
            for citation in &entry.citations {
                if self.revoked_sources.contains(&citation.source_id) {
                    continue;
                }
                let mut refreshed = citation.clone();
                if let Some(version) = note_versions.get(&citation.source_id) {
                    refreshed.source_version = *version;
                }
                remaining.push(refreshed);
            }
            entry.citations = merge_citations(Vec::new(), remaining);
            if entry.citations.is_empty() {
                entry.state = EntryState::Revoked;
            } else if matches!(
                entry.state,
                EntryState::Active | EntryState::Candidate | EntryState::NeedsReverification
            ) {
                entry.state = EntryState::NeedsReverification;
            }
            entry.version += 1;
        }
        self.record_audit(AuditKind::SourceRevoked {
            source_id: source_id.to_string(),
        });
        self.invalidate_cache();
    }

    /// Revoke a bounded batch of run records older than a host-selected cutoff.
    ///
    /// Scope matching follows the same exact-boundary rule as recall. Existing
    /// audit records are retained. Each run is revoked at most once, so the
    /// same schedule can resume after an interruption without reapplying a
    /// previously completed revocation.
    pub fn expire_runs(&mut self, scope: &MemoryScope, before_ms: u64, limit: usize) -> usize {
        if limit == 0 {
            return 0;
        }
        let mut expired = BTreeSet::new();
        for run in self.runs.values() {
            if run.scope.visible_to(scope)
                && run.updated_at_ms < before_ms
                && !self.revoked_sources.contains(&run.run_id)
            {
                expired.insert((run.updated_at_ms, run.run_id.as_str()));
                if expired.len() > limit {
                    expired.pop_last();
                }
            }
        }
        let ids: Vec<_> = expired.into_iter().map(|(_, id)| id.to_owned()).collect();
        for id in &ids {
            self.revoke_source(id);
        }
        let count = ids.len();
        count
    }

    /// Returns a knowledge entry.
    pub fn entry(&self, entry_id: &str) -> Option<&KnowledgeEntry> {
        self.entries.get(entry_id)
    }

    /// Returns a note.
    pub fn note(&self, note_id: &str) -> Option<&MemoryNote> {
        self.notes.get(note_id)
    }

    /// Returns all entries (for audit/inspection).
    pub fn entries(&self) -> impl Iterator<Item = &KnowledgeEntry> {
        self.entries.values()
    }

    /// Builds an injection under `budget_bytes` for `scope` and `query`.
    ///
    /// Only `Active` entries with no surviving revoked citation in exactly the
    /// requested scope are eligible. Results are deterministic and cached; any
    /// revocation, activation or consolidation invalidates the cache.
    pub fn inject(
        &mut self,
        scope: &MemoryScope,
        query: &str,
        budget_bytes: usize,
    ) -> InjectionResult {
        if let Some(cache) = &self.cache {
            if &cache.scope == scope && cache.query == query && cache.budget_bytes == budget_bytes {
                // Defense in depth: re-filter cached items against revoked
                // entries so a stale cache can never serve revoked content.
                let mut result = cache.result.clone();
                result
                    .items
                    .retain(|item| self.is_injectable(&item.entry_id, scope));
                result.skipped_over_budget.retain(|entry_id| {
                    self.entries
                        .get(entry_id)
                        .is_some_and(|entry| self.entry_is_current(entry))
                });
                result.used_bytes = result.items.iter().map(|item| item.text.len()).sum();
                return result;
            }
        }
        let tokens = query_tokens(query);
        let mut eligible: Vec<&KnowledgeEntry> = self
            .entries
            .values()
            .filter(|entry| {
                entry.state == EntryState::Active
                    && entry.scope.visible_to(scope)
                    && entry.conflict.is_none()
                    && self.entry_is_current(entry)
            })
            .collect();
        eligible.sort_by(|a, b| {
            let a_score = lexical_score(&format!("{} {}", a.title, a.body), &tokens);
            let b_score = lexical_score(&format!("{} {}", b.title, b.body), &tokens);
            b_score
                .cmp(&a_score)
                .then_with(|| b.version.cmp(&a.version))
                .then_with(|| a.id.cmp(&b.id))
        });
        if !tokens.is_empty() {
            eligible.retain(|entry| {
                lexical_score(&format!("{} {}", entry.title, entry.body), &tokens) > 0
            });
        }
        let mut items = Vec::new();
        let mut skipped_over_budget = Vec::new();
        let mut used_bytes = 0usize;
        for entry in eligible {
            let text = format!("{}: {}", entry.title, entry.body);
            let size = text.len();
            if used_bytes + size > budget_bytes {
                skipped_over_budget.push(entry.id.clone());
                continue;
            }
            used_bytes += size;
            items.push(InjectedEntry {
                entry_id: entry.id.clone(),
                version: entry.version,
                text,
                citations: entry.citations.clone(),
            });
        }
        let result = InjectionResult {
            items,
            skipped_over_budget,
            used_bytes,
        };
        self.cache = Some(InjectionCache {
            scope: scope.clone(),
            query: query.to_string(),
            budget_bytes,
            result: result.clone(),
        });
        result
    }

    fn entry_is_current(&self, entry: &KnowledgeEntry) -> bool {
        !entry.citations.is_empty()
            && entry.citations.iter().all(|citation| {
                !self.revoked_sources.contains(&citation.source_id)
                    && self
                        .notes
                        .get(&citation.source_id)
                        .is_none_or(|note| normalized_equal(&note.text, &entry.body))
                    && citation_source_current(
                        &self.runs,
                        &self.notes,
                        &self.revoked_sources,
                        &entry.scope,
                        citation,
                        0,
                    )
            })
    }

    fn is_injectable(&self, entry_id: &str, scope: &MemoryScope) -> bool {
        self.entries.get(entry_id).is_some_and(|entry| {
            entry.state == EntryState::Active
                && entry.scope.visible_to(scope)
                && entry.conflict.is_none()
                && self.entry_is_current(entry)
        })
    }

    /// Re-reviews a note after a partial source revocation: replaces its text
    /// with content that no longer relies on revoked sources, clears
    /// `review_required`, bumps the version and forces derived entries through
    /// re-verification.
    pub fn reverify_note(
        &mut self,
        note_id: &str,
        reviewed_text: impl Into<String>,
    ) -> Result<u64, LayeredMemoryError> {
        let snapshot = self
            .notes
            .get(note_id)
            .cloned()
            .ok_or_else(|| LayeredMemoryError::NoteNotFound(note_id.to_string()))?;
        if snapshot.revoked
            || snapshot.citations.is_empty()
            || self.revoked_sources.contains(note_id)
            || !snapshot.citations.iter().all(|citation| {
                citation_source_current(
                    &self.runs,
                    &self.notes,
                    &self.revoked_sources,
                    &snapshot.scope,
                    citation,
                    1,
                )
            })
        {
            return Err(LayeredMemoryError::InvalidTransition {
                id: note_id.to_string(),
                action: "reverify a revoked or uncited note",
                state: EntryState::Revoked,
            });
        }
        let reviewed_text = reviewed_text.into();
        if reviewed_text.trim().is_empty() {
            return Err(LayeredMemoryError::InvalidTransition {
                id: note_id.to_string(),
                action: "reverify with empty text",
                state: EntryState::NeedsReverification,
            });
        }
        let note = self
            .notes
            .get_mut(note_id)
            .ok_or_else(|| LayeredMemoryError::NoteNotFound(note_id.to_string()))?;
        note.text = reviewed_text;
        note.review_required = false;
        note.version += 1;
        let version = note.version;
        for entry in self.entries.values_mut() {
            let mut cited = false;
            for citation in &mut entry.citations {
                if citation.source_id == note_id {
                    citation.source_version = version;
                    cited = true;
                }
            }
            if cited {
                if entry.citations.len() == 1 {
                    entry.body.clone_from(&note.text);
                }
                if matches!(entry.state, EntryState::Active | EntryState::Candidate) {
                    entry.state = EntryState::NeedsReverification;
                }
                entry.version += 1;
            }
        }
        self.invalidate_cache();
        Ok(version)
    }

    /// Promotes a note into a candidate knowledge entry that cites the note.
    ///
    /// The note must exist and not be revoked. If an entry already cites the
    /// current note version the existing entry id is returned. The entry stays
    /// `Candidate` and must be explicitly activated after verification.
    pub fn promote_note(
        &mut self,
        note_id: &str,
        title: impl Into<String>,
    ) -> Result<String, LayeredMemoryError> {
        let note = self
            .notes
            .get(note_id)
            .cloned()
            .ok_or_else(|| LayeredMemoryError::NoteNotFound(note_id.to_string()))?;
        if note.revoked
            || note.review_required
            || note.citations.is_empty()
            || self.revoked_sources.contains(note_id)
            || !note.citations.iter().all(|citation| {
                citation_source_current(
                    &self.runs,
                    &self.notes,
                    &self.revoked_sources,
                    &note.scope,
                    citation,
                    0,
                )
            })
        {
            return Err(LayeredMemoryError::InvalidTransition {
                id: note_id.to_string(),
                action: "promote a revoked, uncited or unverified note",
                state: EntryState::Revoked,
            });
        }
        if let Some(existing) = self.entries.values().find(|entry| {
            entry.scope == note.scope
                && entry.citations.iter().any(|citation| {
                    citation.source_id == note_id && citation.source_version == note.version
                })
        }) {
            return Ok(existing.id.clone());
        }
        let id = self.next_id("entry");
        self.entries.insert(
            id.clone(),
            KnowledgeEntry {
                id: id.clone(),
                scope: note.scope.clone(),
                topic: None,
                title: title.into(),
                body: note.text.clone(),
                citations: vec![MemoryCitation {
                    source_id: note_id.to_string(),
                    source_version: note.version,
                    quote: None,
                }],
                conflict: None,
                state: EntryState::Candidate,
                version: 1,
                verified_evidence_version: None,
                verifier: None,
            },
        );
        self.invalidate_cache();
        Ok(id)
    }

    fn collect_trace_runs<'a>(
        &'a self,
        citations: &[MemoryCitation],
        scope_filter: Option<&MemoryScope>,
        depth: usize,
        visited: &mut BTreeSet<String>,
        out: &mut Vec<&'a RunRecord>,
    ) {
        if depth > 8 {
            return;
        }
        for citation in citations {
            if !visited.insert(citation.source_id.clone()) {
                continue;
            }
            if let Some(run) = self.runs.get(&citation.source_id) {
                if scope_filter.is_none_or(|scope| run.scope == *scope) {
                    out.push(run);
                }
            } else if let Some(note) = self.notes.get(&citation.source_id) {
                self.collect_trace_runs(&note.citations, scope_filter, depth + 1, visited, out);
            }
        }
    }

    /// Traces an entry back to the original run records it cites, in citation
    /// order and recursively through cited notes. Sources this store cannot
    /// resolve are omitted; callers can still inspect the citation ids.
    pub fn trace_entry(&self, entry_id: &str) -> Vec<&RunRecord> {
        let Some(entry) = self.entries.get(entry_id) else {
            return Vec::new();
        };
        let mut visited = BTreeSet::new();
        let mut out = Vec::new();
        self.collect_trace_runs(
            &entry.citations,
            Some(&entry.scope),
            0,
            &mut visited,
            &mut out,
        );
        out
    }

    /// Traces an injected item back to its original run records, recursively
    /// expanding cited notes.
    pub fn trace_injected(&self, item: &InjectedEntry) -> Vec<&RunRecord> {
        let Some(entry) = self.entries.get(&item.entry_id) else {
            return Vec::new();
        };
        let mut visited = BTreeSet::new();
        let mut out = Vec::new();
        self.collect_trace_runs(
            &item.citations,
            Some(&entry.scope),
            0,
            &mut visited,
            &mut out,
        );
        out
    }

    /// Serializes the whole store to JSON for restart recovery.
    ///
    /// Schema version 1: all fields added after the initial format must carry
    /// `#[serde(default)]` so older snapshots remain readable; cache contents
    /// are never persisted and are rebuilt lazily after restore.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Restores a store from JSON produced by [`Self::to_json`].
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

fn merge_citations(
    existing: Vec<MemoryCitation>,
    incoming: Vec<MemoryCitation>,
) -> Vec<MemoryCitation> {
    let mut by_source: BTreeMap<String, MemoryCitation> = BTreeMap::new();
    for citation in existing.into_iter().chain(incoming) {
        match by_source.get_mut(&citation.source_id) {
            Some(current) if citation.source_version >= current.source_version => {
                *current = citation;
            }
            Some(_) => {}
            None => {
                by_source.insert(citation.source_id.clone(), citation);
            }
        }
    }
    by_source.into_values().collect()
}

fn note_citations_valid(
    runs: &BTreeMap<String, RunRecord>,
    notes: &BTreeMap<String, MemoryNote>,
    revoked: &BTreeSet<String>,
    note: &MemoryNote,
    depth: usize,
) -> bool {
    !note.revoked
        && !note.review_required
        && !note.citations.is_empty()
        && depth <= 8
        && note.citations.iter().all(|citation| {
            citation_source_current(runs, notes, revoked, &note.scope, citation, depth)
        })
}

fn citation_source_current(
    runs: &BTreeMap<String, RunRecord>,
    notes: &BTreeMap<String, MemoryNote>,
    revoked: &BTreeSet<String>,
    scope: &MemoryScope,
    citation: &MemoryCitation,
    depth: usize,
) -> bool {
    if depth > 8 || revoked.contains(&citation.source_id) {
        return false;
    }
    if let Some(run) = runs.get(&citation.source_id) {
        return run.scope == *scope && run.authorized && run.version == citation.source_version;
    }
    if let Some(note) = notes.get(&citation.source_id) {
        if note.scope != *scope || note.revoked || note.version != citation.source_version {
            return false;
        }
        return note_citations_valid(runs, notes, revoked, note, depth + 1);
    }
    // Unknown/missing sources are not current: an entry citing a source this
    // store cannot verify must not be activated or injected.
    false
}

/// Merges two bodies while preserving every distinct line from the old and
/// new evidence (normalized duplicate lines are collapsed).
fn merge_body_lines(existing: &str, incoming: &str) -> String {
    let mut seen = BTreeSet::new();
    let mut lines = Vec::new();
    for line in existing
        .lines()
        .chain(incoming.lines())
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let key = normalize(line);
        if seen.insert(key) {
            lines.push(line.to_string());
        }
    }
    lines.join("\n")
}

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn normalized_equal(a: &str, b: &str) -> bool {
    normalize(a) == normalize(b)
}

fn query_tokens(query: &str) -> Vec<String> {
    query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|token| !token.is_empty())
        .map(|token| token.to_lowercase())
        .collect()
}

fn lexical_score(text: &str, tokens: &[String]) -> usize {
    if tokens.is_empty() {
        return 0;
    }
    let lower = text.to_lowercase();
    tokens
        .iter()
        .filter(|token| lower.contains(token.as_str()))
        .count()
}

impl Serialize for LayeredMemory {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("LayeredMemory", 8)?;
        state.serialize_field("runs", &self.runs)?;
        state.serialize_field("notes", &self.notes)?;
        state.serialize_field("entries", &self.entries)?;
        state.serialize_field("revoked_sources", &self.revoked_sources)?;
        state.serialize_field("processed_versions", &self.processed_versions)?;
        state.serialize_field("processed_batches", &self.processed_batches)?;
        state.serialize_field("audit", &self.audit)?;
        state.serialize_field("next_id", &self.next_id)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for LayeredMemory {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw {
            runs: BTreeMap<String, RunRecord>,
            notes: BTreeMap<String, MemoryNote>,
            entries: BTreeMap<String, KnowledgeEntry>,
            revoked_sources: BTreeSet<String>,
            processed_versions: BTreeMap<String, u64>,
            processed_batches: BTreeSet<String>,
            audit: Vec<AuditRecord>,
            next_id: u64,
        }
        let raw = Raw::deserialize(deserializer)?;
        Ok(Self {
            runs: raw.runs,
            notes: raw.notes,
            entries: raw.entries,
            revoked_sources: raw.revoked_sources,
            processed_versions: raw.processed_versions,
            processed_batches: raw.processed_batches,
            audit: raw.audit,
            cache: None,
            next_id: raw.next_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope() -> MemoryScope {
        MemoryScope::project("tenant-a", "proj-1")
    }

    fn record(run_id: &str, content: &str) -> RunRecord {
        RunRecord {
            run_id: run_id.to_string(),
            scope: scope(),
            topic: Some("build-toolchain".to_string()),
            version: 1,
            content: content.to_string(),
            authorized: true,
            updated_at_ms: 0,
        }
    }

    #[test]
    fn injected_entry_traces_back_to_original_run() {
        let mut memory = LayeredMemory::new();
        memory.put_run(record("run-1", "project must build with Rust 1.85"));
        let summary = memory.consolidate(
            "batch-1",
            &[record("run-1", "project must build with Rust 1.85")],
        );
        assert_eq!(summary.created, 1);
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();

        let result = memory.inject(&scope(), "Rust", 512);
        assert_eq!(result.items.len(), 1);
        let traced = memory.trace_injected(&result.items[0]);
        assert_eq!(traced.len(), 1);
        assert_eq!(traced[0].run_id, "run-1");
        assert_eq!(memory.trace_entry(&entry_id)[0].run_id, "run-1");
    }

    #[test]
    fn replacing_a_run_invalidates_active_entries_and_blocks_injection() {
        let mut memory = LayeredMemory::new();
        let run = record("run-1", "project must build with Rust 1.85");
        memory.put_run(run.clone());
        memory.consolidate("batch-1", std::slice::from_ref(&run));
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();
        assert_eq!(memory.inject(&scope(), "Rust", 512).items.len(), 1);

        let mut updated = run;
        updated.version = 2;
        updated.content = "project must build with Rust 1.90".to_string();
        memory.put_run(updated.clone());
        assert_eq!(
            memory.entry(&entry_id).unwrap().state,
            EntryState::NeedsReverification
        );
        assert!(memory.inject(&scope(), "Rust", 512).items.is_empty());
        assert!(matches!(
            memory.reverify(&entry_id, "human-review"),
            Err(LayeredMemoryError::NoValidEvidence(_))
        ));

        memory.consolidate("batch-2", &[updated]);
        assert_eq!(
            memory.entry(&entry_id).unwrap().state,
            EntryState::Candidate
        );
        memory.activate(&entry_id, "human-review").unwrap();
        let refreshed = memory.inject(&scope(), "Rust", 512);
        assert_eq!(refreshed.items.len(), 1);
        assert!(refreshed.items[0].text.contains("Rust 1.90"));
    }

    #[test]
    fn cache_refilter_recomputes_budget_accounting_after_revocation() {
        let mut memory = LayeredMemory::new();
        let mut a = record("run-a", "alpha rust guidance");
        a.topic = Some("a".to_string());
        let mut b = record("run-b", "beta rust guidance");
        b.topic = Some("b".to_string());
        memory.put_run(a.clone());
        memory.put_run(b.clone());
        memory.consolidate("batch-1", &[a, b]);
        for entry in memory
            .entries()
            .map(|entry| entry.id.clone())
            .collect::<Vec<_>>()
        {
            memory.activate(&entry, "human-review").unwrap();
        }
        let small = memory.inject(&scope(), "rust", 10);
        assert_eq!(small.items.len(), 0);
        assert_eq!(small.skipped_over_budget.len(), 2);

        memory.revoke_source("run-a");
        let cached = memory.inject(&scope(), "rust", 10);
        assert_eq!(cached.used_bytes, 0);
        assert_eq!(cached.items.len(), 0);
        assert_eq!(cached.skipped_over_budget.len(), 1);
    }

    #[test]
    fn consolidation_is_idempotent_and_merges_citations() {
        let mut memory = LayeredMemory::new();
        let first = record("run-1", "project must build with Rust 1.85");
        let mut second = record("run-2", "project must build with Rust 1.85");
        second.version = 2;
        let summary = memory.consolidate("batch-1", &[first.clone(), second.clone()]);
        assert_eq!(summary.created, 1);
        assert_eq!(memory.entries().count(), 1);
        let entry = memory.entries().next().unwrap();
        assert_eq!(entry.citations.len(), 2);

        // Re-running the same batch is a no-op.
        let repeat = memory.consolidate("batch-1", &[first.clone(), second.clone()]);
        assert_eq!(repeat.created, 0);
        assert_eq!(repeat.merged, 0);
        assert_eq!(repeat.skipped, 2);
        assert_eq!(memory.entries().count(), 1);

        // A new batch with an already processed version is skipped.
        let again = memory.consolidate("batch-2", &[first]);
        assert_eq!(again.created, 0);
        assert_eq!(again.skipped, 1);
    }

    #[test]
    fn stale_and_ambiguous_batches_never_overwrite_cited_evidence() {
        let mut memory = LayeredMemory::new();
        let a = record("id", "evidence");
        let b = record("id", "different");
        assert_eq!(
            memory
                .consolidate("ambiguous", &[a.clone(), b.clone()])
                .skipped,
            2
        );
        assert!(memory.runs.is_empty());
        memory.consolidate("first", std::slice::from_ref(&a));
        let id = memory.entries().next().unwrap().id.clone();
        memory.activate(&id, "review").unwrap();
        assert_eq!(memory.consolidate("second", &[b]).skipped, 1);
        assert_eq!(memory.trace_entry(&id), vec![&a]);
        let mut updated = record("id", "next");
        updated.version = 2;
        memory.consolidate("mixed", &[updated.clone(), a]);
        assert_eq!(memory.trace_entry(&id), vec![&updated]);
        assert!(memory.inject(&scope(), "", 1024).items.is_empty());
    }

    #[test]
    fn notes_reject_foreign_evidence_including_after_restart() {
        let mut memory = LayeredMemory::new();
        let foreign = MemoryScope::project("tenant-a", "proj-2");
        memory.put_run(record("a", "private"));
        assert!(memory
            .add_note(foreign.clone(), "leak", vec![citation("a", 1)])
            .is_err());
        let note = memory
            .add_note(scope(), "private", vec![citation("a", 1)])
            .unwrap();
        assert!(memory
            .add_note(foreign.clone(), "leak", vec![citation(&note, 1)])
            .is_err());
        let id = memory.promote_note(&note, "summary").unwrap();
        memory.activate(&id, "review").unwrap();
        // Simulate a previously persisted cross-scope citation.
        memory.runs.get_mut("a").unwrap().scope = foreign;
        let mut restored = LayeredMemory::from_json(&memory.to_json().unwrap()).unwrap();
        assert!(restored.inject(&scope(), "", 1024).items.is_empty());
        assert!(restored.promote_note(&note, "again").is_err());
    }

    #[test]
    fn conflicting_sources_are_marked_and_not_injectable() {
        let mut memory = LayeredMemory::new();
        let a = record("run-a", "use Rust 1.85");
        let mut b = record("run-b", "use Rust 1.93");
        b.version = 2;
        let summary = memory.consolidate("batch-1", &[a, b]);
        assert_eq!(summary.created, 1);
        assert_eq!(summary.conflicts_marked, 1);
        let entry = memory.entries().next().unwrap();
        assert!(entry.conflict.is_some());
        assert_eq!(entry.state, EntryState::Candidate);
        let id = entry.id.clone();
        assert!(memory.activate(&id, "human-review").is_err());
        memory.revoke_source("run-b");
        assert!(memory.reverify(&id, "human-review").is_err());
        assert!(memory.inject(&scope(), "", 1024).items.is_empty());
    }

    #[test]
    fn revoking_a_source_blocks_cached_injection_until_reverified() {
        let mut memory = LayeredMemory::new();
        let a = record("run-a", "project must build with Rust 1.85");
        let mut b = record("run-b", "project must build with Rust 1.85");
        b.version = 2;
        memory.consolidate("batch-1", &[a.clone(), b.clone()]);
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();

        // Warm the injection cache.
        assert_eq!(memory.inject(&scope(), "Rust", 1024).items.len(), 1);
        memory.revoke_source("run-a");
        // The cached result must no longer serve the affected entry.
        assert!(memory.inject(&scope(), "Rust", 1024).items.is_empty());
        let entry = memory.entry(&entry_id).unwrap();
        assert_eq!(entry.state, EntryState::NeedsReverification);
        assert!(entry.citations.iter().all(|c| c.source_id != "run-a"));

        // Re-verification is explicit and restores only the surviving evidence.
        memory.reverify(&entry_id, "human-review").unwrap();
        let entry = memory.entry(&entry_id).unwrap();
        assert_eq!(entry.state, EntryState::Active);
        assert_eq!(entry.citations.len(), 1);
        assert_eq!(entry.citations[0].source_id, "run-b");
        assert_eq!(memory.inject(&scope(), "Rust", 1024).items.len(), 1);

        // Revoking the last remaining source revokes the entry permanently.
        memory.revoke_source("run-b");
        assert_eq!(memory.entry(&entry_id).unwrap().state, EntryState::Revoked);
        assert!(memory.inject(&scope(), "Rust", 1024).items.is_empty());
        assert!(memory.reverify(&entry_id, "human-review").is_err());
    }

    #[test]
    fn no_cross_tenant_or_cross_project_recall() {
        let mut memory = LayeredMemory::new();
        memory.consolidate("batch-1", &[record("run-1", "tenant a secret note")]);
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();

        let other_tenant = MemoryScope::project("tenant-b", "proj-1");
        let other_project = MemoryScope::project("tenant-a", "proj-2");
        let tenant_wide = MemoryScope::tenant("tenant-a");
        assert!(memory.search_runs(&other_tenant, "secret", 10).is_empty());
        assert!(memory
            .inject(&other_tenant, "secret", 1024)
            .items
            .is_empty());
        assert!(memory
            .inject(&other_project, "secret", 1024)
            .items
            .is_empty());
        assert!(memory.inject(&tenant_wide, "secret", 1024).items.is_empty());
        assert_eq!(memory.inject(&scope(), "secret", 1024).items.len(), 1);
    }

    #[test]
    fn injection_respects_budget_and_notes_merge_citations() {
        let mut memory = LayeredMemory::new();
        let a = record("run-a", "alpha rust guidance");
        let mut b = record("run-b", "beta rust guidance");
        b.topic = Some("other-topic".to_string());
        memory.consolidate("batch-1", &[a, b]);
        for entry in memory
            .entries()
            .map(|entry| entry.id.clone())
            .collect::<Vec<_>>()
        {
            memory.activate(&entry, "human-review").unwrap();
        }
        let full = memory.inject(&scope(), "rust", 4096);
        assert_eq!(full.items.len(), 2);
        let small = memory.inject(&scope(), "rust", 10);
        assert_eq!(small.items.len(), 0);
        assert_eq!(small.skipped_over_budget.len(), 2);

        let citation = MemoryCitation {
            source_id: "run-a".to_string(),
            source_version: 1,
            quote: None,
        };
        let note_a = memory
            .add_note(scope(), "Use the pinned toolchain", vec![citation.clone()])
            .unwrap();
        let note_b = memory
            .add_note(
                scope(),
                "Use the pinned toolchain",
                vec![MemoryCitation {
                    source_id: "run-b".to_string(),
                    source_version: 1,
                    quote: None,
                }],
            )
            .unwrap();
        assert_eq!(note_a, note_b);
        assert_eq!(memory.note(&note_a).unwrap().citations.len(), 2);
    }

    #[test]
    fn audit_log_and_restart_round_trip() {
        let mut memory = LayeredMemory::new();
        memory.put_run(record("run-1", "remember the pinned toolchain"));
        let summary = memory.consolidate(
            "batch-1",
            &[record("run-1", "remember the pinned toolchain")],
        );
        assert_eq!(summary.created, 1);
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();
        memory.revoke_source("run-1");
        let kinds: Vec<&AuditKind> = memory
            .audit_log()
            .iter()
            .map(|record| &record.event)
            .collect();
        assert!(kinds
            .iter()
            .any(|kind| matches!(kind, AuditKind::Consolidated { .. })));
        assert!(kinds
            .iter()
            .any(|kind| matches!(kind, AuditKind::EntryActivated { .. })));
        assert!(kinds
            .iter()
            .any(|kind| matches!(kind, AuditKind::SourceRevoked { .. })));

        let json = memory.to_json().unwrap();
        let restored = LayeredMemory::from_json(&json).unwrap();
        assert_eq!(
            restored.entry(&entry_id).unwrap().state,
            EntryState::Revoked
        );
        assert_eq!(restored.audit_log().len(), memory.audit_log().len());
    }

    #[test]
    fn interrupted_offline_batch_resumes_incrementally_without_duplicates() {
        let mut memory = LayeredMemory::new();
        let first = record("run-1", "project must build with Rust 1.85");
        let second = record("run-2", "project must build with Rust 1.85");
        // First batch processed only run-1 before the offline job was interrupted.
        let first_summary = memory.consolidate("batch-1", std::slice::from_ref(&first));
        assert_eq!(first_summary.created, 1);
        let entry_id = memory.entries().next().unwrap().id.clone();
        assert_eq!(memory.entry(&entry_id).unwrap().citations.len(), 1);

        // The resumed batch repeats the already-processed record and adds run-2.
        let resumed = memory.consolidate("batch-2", &[first.clone(), second.clone()]);
        assert_eq!(resumed.created, 0);
        assert_eq!(resumed.merged, 1);
        assert_eq!(resumed.skipped, 1);
        let entry = memory.entry(&entry_id).unwrap();
        assert_eq!(entry.citations.len(), 2);
        assert_eq!(entry.version, 2);
        assert_eq!(memory.entries().count(), 1);

        // Re-running the same batch is a no-op; the audit log keeps both runs.
        let repeat = memory.consolidate("batch-2", &[first, second]);
        assert_eq!(repeat.created, 0);
        assert_eq!(repeat.merged, 0);
        assert_eq!(repeat.skipped, 2);
        assert_eq!(memory.entry(&entry_id).unwrap().citations.len(), 2);
        assert_eq!(memory.entries().count(), 1);
        let consolidated_events = memory
            .audit_log()
            .iter()
            .filter(|record| matches!(record.event, AuditKind::Consolidated { .. }))
            .count();
        assert_eq!(consolidated_events, 2);
    }

    #[test]
    fn entry_citing_an_unknown_source_is_not_injected() {
        let mut memory = LayeredMemory::new();
        let rec = record("run-1", "project must build with Rust 1.85");
        memory.consolidate("batch-1", std::slice::from_ref(&rec));
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();
        assert_eq!(memory.inject(&scope(), "Rust", 1024).items.len(), 1);

        // Simulate a restored record whose citation points at a source the
        // store does not know (missing/external). It must not be injectable.
        let mut json: serde_json::Value = serde_json::from_str(&memory.to_json().unwrap()).unwrap();
        let entry = json["entries"]
            .as_object_mut()
            .unwrap()
            .get_mut(&entry_id)
            .unwrap();
        entry["citations"][0]["source_id"] =
            serde_json::Value::String("missing-source".to_string());
        let mut restored = LayeredMemory::from_json(&json.to_string()).unwrap();
        assert_eq!(restored.entry(&entry_id).unwrap().state, EntryState::Active);
        let result = restored.inject(&scope(), "Rust", 1024);
        assert!(
            result.items.is_empty(),
            "an entry citing an unknown source must not be injected"
        );
    }

    #[test]
    fn untopiced_identical_content_is_deduplicated_across_runs() {
        let mut memory = LayeredMemory::new();
        let mut a = record("run-a", "project must build with Rust 1.85");
        a.topic = None;
        let mut b = record("run-b", "project must build with Rust 1.85");
        b.topic = None;
        let summary = memory.consolidate("batch-1", &[a.clone(), b.clone()]);
        assert_eq!(summary.created, 1);
        assert_eq!(summary.merged, 1);
        assert_eq!(memory.entries().count(), 1);
        let entry = memory.entries().next().unwrap();
        assert_eq!(entry.citations.len(), 2);
        assert_eq!(entry.version, 2);
        assert_eq!(entry.state, EntryState::Candidate);
        assert!(entry.topic.is_none());

        // Re-running the same batch is idempotent.
        let repeat = memory.consolidate("batch-1", &[a.clone(), b.clone()]);
        assert_eq!(repeat.created, 0);
        assert_eq!(repeat.merged, 0);
        assert_eq!(repeat.skipped, 2);
        assert_eq!(memory.entries().count(), 1);
        assert_eq!(memory.entries().next().unwrap().citations.len(), 2);

        // A new batch with already-processed run versions is a no-op too.
        let second = memory.consolidate("batch-2", &[a, b]);
        assert_eq!(second.created, 0);
        assert_eq!(second.merged, 0);
        assert_eq!(second.skipped, 2);
        assert_eq!(memory.entries().count(), 1);
    }

    fn citation(source_id: &str, version: u64) -> MemoryCitation {
        MemoryCitation {
            source_id: source_id.to_string(),
            source_version: version,
            quote: None,
        }
    }

    fn topic_record(run_id: &str, content: &str, version: u64) -> RunRecord {
        let mut record = record(run_id, content);
        record.version = version;
        record
    }

    #[test]
    fn note_partial_revocation_propagates_and_reverify_restores_remaining_evidence() {
        let mut memory = LayeredMemory::new();
        let first = record("run-1", "alpha");
        let second = record("run-2", "beta");
        memory.put_run(first);
        memory.put_run(second);
        let note_id = memory
            .add_note(
                scope(),
                "summary of alpha and beta",
                vec![citation("run-1", 1), citation("run-2", 1)],
            )
            .unwrap();
        let entry_id = memory.promote_note(&note_id, "Summary").unwrap();
        memory.activate(&entry_id, "human-review").unwrap();
        assert_eq!(memory.inject(&scope(), "summary", 4096).items.len(), 1);

        // Revoking one source keeps the note (with the surviving citation) but
        // forces the derived entry through re-verification.
        memory.revoke_source("run-1");
        let note = memory.note(&note_id).unwrap();
        assert!(!note.revoked);
        assert!(note.review_required);
        assert_eq!(note.citations.len(), 1);
        assert_eq!(note.citations[0].source_id, "run-2");
        assert_eq!(
            memory.entry(&entry_id).unwrap().state,
            EntryState::NeedsReverification
        );
        assert!(memory.inject(&scope(), "summary", 4096).items.is_empty());
        // The note text may still describe the revoked source, so the derived
        // entry cannot be re-verified until the note itself is re-reviewed.
        assert!(memory.reverify(&entry_id, "human-review").is_err());
        assert!(memory.promote_note(&note_id, "Again").is_err());
        let version = memory.reverify_note(&note_id, "summary of beta").unwrap();
        assert_eq!(version, 3);
        assert!(!memory.note(&note_id).unwrap().review_required);

        memory.reverify(&entry_id, "human-review").unwrap();
        let injected = memory.inject(&scope(), "summary", 4096);
        assert_eq!(injected.items.len(), 1);
        assert!(injected.items[0].text.contains("summary of beta"));
        assert!(!injected.items[0].text.contains("alpha"));

        // Revoking the last source revokes the note and the derived entry
        // instead of leaving it stuck in Active.
        memory.revoke_source("run-2");
        assert!(memory.note(&note_id).unwrap().revoked);
        assert_eq!(memory.entry(&entry_id).unwrap().state, EntryState::Revoked);
        assert!(memory.reverify(&entry_id, "human-review").is_err());
        assert!(memory.inject(&scope(), "summary", 4096).items.is_empty());
    }

    #[test]
    fn put_run_updates_no_topic_entry_and_ignores_older_versions() {
        let mut memory = LayeredMemory::new();
        let mut initial = record("run-1", "version one");
        initial.topic = None;
        memory.put_run(initial.clone());
        memory.consolidate("batch-1", std::slice::from_ref(&initial));
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();

        let mut updated = initial.clone();
        updated.version = 2;
        updated.content = "version two".to_string();
        memory.put_run(updated.clone());
        assert_eq!(
            memory.entry(&entry_id).unwrap().state,
            EntryState::NeedsReverification
        );
        // An older version must not downgrade or re-invalidate the store.
        memory.put_run(initial.clone());
        assert_eq!(
            memory.trace_entry(&entry_id)[0].version,
            2,
            "older put_run must be ignored"
        );

        let summary = memory.consolidate("batch-2", std::slice::from_ref(&updated));
        assert_eq!(summary.merged, 1);
        let entry = memory.entry(&entry_id).unwrap();
        assert_eq!(entry.citations[0].source_version, 2);
        assert_eq!(entry.state, EntryState::Candidate);
        memory.activate(&entry_id, "human-review").unwrap();
        let injected = memory.inject(&scope(), "version two", 4096);
        assert_eq!(injected.items.len(), 1);
        assert!(injected.items[0].text.contains("version two"));
        let repeat = memory.consolidate("batch-3", std::slice::from_ref(&updated));
        assert_eq!(repeat.skipped, 1);
    }

    #[test]
    fn run_version_update_invalidates_note_derived_entries_and_recovers() {
        let mut memory = LayeredMemory::new();
        let first = record("run-1", "version one");
        memory.put_run(first.clone());
        let note_id = memory
            .add_note(scope(), "summary v1", vec![citation("run-1", 1)])
            .unwrap();
        let entry_id = memory.promote_note(&note_id, "Summary").unwrap();
        memory.activate(&entry_id, "human-review").unwrap();
        assert_eq!(memory.inject(&scope(), "summary", 4096).items.len(), 1);

        // A new run version refreshes the note citation but marks the note for
        // review and moves the derived entry to NeedsReverification.
        let mut updated = first;
        updated.version = 2;
        updated.content = "version two".to_string();
        memory.try_put_run(updated).unwrap();
        let note = memory.note(&note_id).unwrap();
        assert!(note.review_required);
        assert_eq!(note.version, 2);
        assert_eq!(note.citations[0].source_version, 2);
        assert_eq!(
            memory.entry(&entry_id).unwrap().state,
            EntryState::NeedsReverification
        );
        assert!(memory.inject(&scope(), "summary", 4096).items.is_empty());
        // Direct entry re-verification waits for the note text to be reviewed.
        assert!(memory.reverify(&entry_id, "human-review").is_err());

        let version = memory.reverify_note(&note_id, "summary v2").unwrap();
        assert_eq!(version, 3);
        assert!(!memory.note(&note_id).unwrap().review_required);
        memory.reverify(&entry_id, "human-review").unwrap();
        assert_eq!(memory.entry(&entry_id).unwrap().state, EntryState::Active);
        assert_eq!(memory.inject(&scope(), "summary", 4096).items.len(), 1);
    }

    #[test]
    fn same_content_new_run_version_can_be_reverified_without_reconsolidation() {
        let mut memory = LayeredMemory::new();
        let mut initial = record("run-1", "stable content");
        initial.topic = None;
        memory.put_run(initial.clone());
        memory.consolidate("batch-1", std::slice::from_ref(&initial));
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();

        let mut updated = initial.clone();
        updated.version = 2;
        memory.put_run(updated.clone());
        let summary = memory.consolidate("batch-2", std::slice::from_ref(&updated));
        assert_eq!(summary.merged, 1);
        assert_eq!(
            memory.entry(&entry_id).unwrap().state,
            EntryState::NeedsReverification
        );
        memory.reverify(&entry_id, "human-review").unwrap();
        assert_eq!(memory.inject(&scope(), "stable", 4096).items.len(), 1);
    }

    #[test]
    fn note_promotion_traces_recursively_to_original_runs() {
        let mut memory = LayeredMemory::new();
        memory.put_run(record("run-1", "alpha evidence"));
        memory.put_run(record("run-2", "beta evidence"));
        let note_id = memory
            .add_note(
                scope(),
                "combined guidance",
                vec![citation("run-1", 1), citation("run-2", 1)],
            )
            .unwrap();
        let entry_id = memory.promote_note(&note_id, "Guidance").unwrap();
        // Promotion is idempotent for the same note version.
        assert_eq!(
            memory.promote_note(&note_id, "Guidance again").unwrap(),
            entry_id
        );
        memory.activate(&entry_id, "human-review").unwrap();
        let injected = memory.inject(&scope(), "guidance", 4096);
        assert_eq!(injected.items.len(), 1);
        let traced = memory.trace_injected(&injected.items[0]);
        let ids: Vec<&str> = traced.iter().map(|record| record.run_id.as_str()).collect();
        assert_eq!(ids, vec!["run-1", "run-2"]);
        assert_eq!(memory.trace_entry(&entry_id).len(), 2);
    }

    #[test]
    fn conflicting_entries_keep_old_evidence_and_conflict_flag_on_new_batches() {
        let mut memory = LayeredMemory::new();
        let first = topic_record("run-a", "use Rust 1.85", 1);
        let second = topic_record("run-b", "use Rust 1.93", 2);
        let summary = memory.consolidate("batch-1", &[first, second]);
        assert_eq!(summary.conflicts_marked, 1);
        let entry_id = memory.entries().next().unwrap().id.clone();
        let third = topic_record("run-c", "use Rust 1.85", 3);
        let summary = memory.consolidate("batch-2", &[third]);
        assert_eq!(summary.merged, 1);
        let entry = memory.entry(&entry_id).unwrap();
        assert!(entry.conflict.is_some(), "conflict must not be cleared");
        assert_eq!(entry.citations.len(), 3);
        assert!(entry.body.contains("use Rust 1.85"));
        assert!(entry.body.contains("use Rust 1.93"));
        assert!(memory.activate(&entry_id, "human-review").is_err());
        assert!(memory.inject(&scope(), "Rust", 4096).items.is_empty());
    }

    #[test]
    fn revoked_and_unauthorized_runs_are_excluded_from_search_and_consolidation() {
        let mut memory = LayeredMemory::new();
        memory.put_run(record("run-visible", "visible alpha"));
        let mut unauthorized = record("run-private", "private alpha");
        unauthorized.authorized = false;
        memory.put_run(unauthorized);
        memory.put_run(record("run-revoked", "revoked alpha"));
        memory.revoke_source("run-revoked");

        let hits = memory.search_runs(&scope(), "alpha", 10);
        let ids: Vec<&str> = hits.iter().map(|record| record.run_id.as_str()).collect();
        assert_eq!(ids, vec!["run-visible"]);

        let mut fresh = LayeredMemory::new();
        fresh.revoke_source("run-revoked");
        let revoked = record("run-revoked", "revoked alpha");
        let summary = fresh.consolidate("batch-1", &[revoked]);
        assert_eq!(summary.skipped, 1);
        let json = fresh.to_json().unwrap();
        assert!(!json.contains("revoked alpha"));
    }

    #[test]
    fn same_version_content_change_is_rejected_and_does_not_reactivate_old_body() {
        let mut memory = LayeredMemory::new();
        let initial = record("run-1", "original body");
        memory.put_run(initial.clone());
        memory.consolidate("batch-1", std::slice::from_ref(&initial));
        let entry_id = memory.entries().next().unwrap().id.clone();
        memory.activate(&entry_id, "human-review").unwrap();
        assert_eq!(memory.inject(&scope(), "original", 1024).items.len(), 1);

        let mut conflicting = record("run-1", "silently changed body");
        conflicting.version = 1;
        assert!(matches!(
            memory.try_put_run(conflicting.clone()),
            Err(LayeredMemoryError::RunVersionConflict { .. })
        ));
        memory.put_run(conflicting);
        // Stored run and active entry body are unchanged.
        assert_eq!(memory.entry(&entry_id).unwrap().state, EntryState::Active);
        assert!(memory.inject(&scope(), "original", 1024).items.len() == 1);
        assert!(!memory
            .inject(&scope(), "silently", 1024)
            .items
            .iter()
            .any(|item| item.text.contains("silently")));

        // Bumping the version invalidates the entry and allows reverify only
        // against the new source version after consolidation.
        let mut updated = record("run-1", "new body");
        updated.version = 2;
        memory.put_run(updated.clone());
        assert_eq!(
            memory.entry(&entry_id).unwrap().state,
            EntryState::NeedsReverification
        );
        memory.consolidate("batch-2", &[updated]);
        assert!(memory
            .entry(&entry_id)
            .unwrap()
            .citations
            .iter()
            .all(|citation| citation.source_version == 2));
        memory.activate(&entry_id, "human-review").unwrap();
        assert_eq!(memory.entry(&entry_id).unwrap().state, EntryState::Active);
        assert!(memory
            .inject(&scope(), "new", 1024)
            .items
            .iter()
            .any(|item| item.text.contains("new body")));
    }

    #[test]
    fn direct_note_revoke_blocks_promote_and_injection() {
        let mut memory = LayeredMemory::new();
        memory.put_run(record("run-1", "evidence"));
        memory.put_run(record("run-2", "more evidence"));
        let note_id = memory
            .add_note(
                scope(),
                "note text",
                vec![citation("run-1", 1), citation("run-2", 1)],
            )
            .unwrap();
        let entry_id = memory.promote_note(&note_id, "Note entry").unwrap();
        memory.activate(&entry_id, "human-review").unwrap();
        assert_eq!(memory.inject(&scope(), "note", 1024).items.len(), 1);

        memory.revoke_source(&note_id);
        let note = memory.note(&note_id).unwrap();
        assert!(note.revoked);
        assert!(note.citations.is_empty());
        assert!(memory.promote_note(&note_id, "Again").is_err());
        assert_eq!(memory.entry(&entry_id).unwrap().state, EntryState::Revoked);
        assert!(memory.inject(&scope(), "note", 1024).items.is_empty());
        assert!(memory.reverify(&entry_id, "human-review").is_err());
    }

    #[test]
    fn add_note_rejects_revoked_or_unknown_citations() {
        let mut memory = LayeredMemory::new();
        memory.put_run(record("run-1", "evidence"));
        memory.revoke_source("run-1");
        assert!(memory
            .add_note(scope(), "bad", vec![citation("run-1", 1)])
            .is_err());
        assert!(memory
            .add_note(scope(), "unknown", vec![citation("missing-run", 1)])
            .is_err());
        // Valid citations still merge normally.
        memory.put_run(record("run-2", "valid evidence"));
        let note_id = memory
            .add_note(scope(), "good", vec![citation("run-2", 1)])
            .unwrap();
        assert_eq!(memory.note(&note_id).unwrap().citations.len(), 1);
        assert!(memory.promote_note(&note_id, "Good").is_ok());
    }
}
