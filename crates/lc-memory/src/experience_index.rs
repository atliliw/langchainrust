//! Pluggable experience retrieval index (0.36.0).
//!
//! The index only ranks candidates. Every search re-reads the record from the
//! store and requires `Active` state plus an exact scope match, so a stale
//! index cannot serve revoked or out-of-scope experience. Hosts can plug in an
//! embedding backend by implementing [`ExperienceIndex`]; the local
//! [`LexicalExperienceIndex`] needs no model or network.

use std::collections::HashMap;
use std::sync::RwLock;

use async_trait::async_trait;

use crate::{ExperienceError, ExperienceRecord, ExperienceScope, ExperienceState, ExperienceStore};

/// Retrieval backend contract.
#[async_trait]
pub trait ExperienceIndex: Send + Sync {
    /// Adds or replaces one version.
    async fn upsert(&self, record: &ExperienceRecord) -> Result<(), ExperienceError>;
    /// Removes one version.
    async fn remove(&self, id: &str, version: u64) -> Result<(), ExperienceError>;
    /// Rebuilds the whole index from the store.
    async fn rebuild(&self, store: &dyn ExperienceStore) -> Result<(), ExperienceError>;
    /// Returns active, in-scope records ordered by relevance.
    async fn search(
        &self,
        store: &dyn ExperienceStore,
        query: &str,
        scope: &ExperienceScope,
        limit: usize,
    ) -> Result<Vec<ExperienceRecord>, ExperienceError>;
}

#[derive(Clone)]
struct Indexed {
    record: ExperienceRecord,
    tokens: HashMap<String, usize>,
    norm: f64,
}

/// Offline lexical index (term frequency).
#[derive(Default)]
pub struct LexicalExperienceIndex {
    entries: RwLock<HashMap<(String, u64), Indexed>>,
}

impl LexicalExperienceIndex {
    /// Creates an empty index.
    pub fn new() -> Self {
        Self::default()
    }

    fn indexed(record: &ExperienceRecord) -> Indexed {
        let tokens = tokenize(&record.content);
        let norm = tokens
            .values()
            .map(|count| (*count as f64) * (*count as f64))
            .sum::<f64>()
            .sqrt()
            .max(1.0);
        Indexed {
            record: record.clone(),
            tokens,
            norm,
        }
    }
}

#[async_trait]
impl ExperienceIndex for LexicalExperienceIndex {
    async fn upsert(&self, record: &ExperienceRecord) -> Result<(), ExperienceError> {
        let entry = Self::indexed(record);
        self.entries
            .write()
            .map_err(|_| ExperienceError::Backend("experience index poisoned".to_string()))?
            .insert((record.id.clone(), record.version), entry);
        Ok(())
    }

    async fn remove(&self, id: &str, version: u64) -> Result<(), ExperienceError> {
        self.entries
            .write()
            .map_err(|_| ExperienceError::Backend("experience index poisoned".to_string()))?
            .remove(&(id.to_string(), version));
        Ok(())
    }

    async fn rebuild(&self, store: &dyn ExperienceStore) -> Result<(), ExperienceError> {
        let records = store.list_all().await?;
        let mut entries = self
            .entries
            .write()
            .map_err(|_| ExperienceError::Backend("experience index poisoned".to_string()))?;
        entries.clear();
        for record in records {
            entries.insert((record.id.clone(), record.version), Self::indexed(&record));
        }
        Ok(())
    }

    async fn search(
        &self,
        store: &dyn ExperienceStore,
        query: &str,
        scope: &ExperienceScope,
        limit: usize,
    ) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query_tokens = tokenize(query);
        if query_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let query_norm = query_tokens
            .values()
            .map(|count| (*count as f64) * (*count as f64))
            .sum::<f64>()
            .sqrt()
            .max(1.0);
        let mut ranked: Vec<(f64, String, u64)> = {
            let entries = self
                .entries
                .read()
                .map_err(|_| ExperienceError::Backend("experience index poisoned".to_string()))?;
            entries
                .values()
                .filter_map(|entry| {
                    let dot: f64 = query_tokens
                        .iter()
                        .map(|(token, count)| {
                            entry
                                .tokens
                                .get(token)
                                .map(|value| (*value as f64) * (*count as f64))
                                .unwrap_or(0.0)
                        })
                        .sum();
                    if dot <= 0.0 {
                        return None;
                    }
                    Some((
                        dot / (query_norm * entry.norm),
                        entry.record.id.clone(),
                        entry.record.version,
                    ))
                })
                .collect()
        };
        ranked.sort_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
        });
        let mut results = Vec::new();
        for (_, id, version) in ranked {
            if results.len() >= limit {
                break;
            }
            let Some(record) = store.get(&id, version).await? else {
                continue;
            };
            if record.state == ExperienceState::Active && record.scope.matches(scope) {
                results.push(record);
            }
        }
        Ok(results)
    }
}

fn tokenize(text: &str) -> HashMap<String, usize> {
    let mut tokens = HashMap::new();
    let mut ascii = String::new();
    let flush = |ascii: &mut String, tokens: &mut HashMap<String, usize>| {
        if !ascii.is_empty() {
            *tokens.entry(std::mem::take(ascii)).or_insert(0) += 1;
        }
    };
    for character in text.chars() {
        if character.is_ascii_alphanumeric() {
            ascii.push(character.to_ascii_lowercase());
        } else if is_cjk(character) {
            flush(&mut ascii, &mut tokens);
            *tokens.entry(character.to_string()).or_insert(0) += 1;
        } else {
            flush(&mut ascii, &mut tokens);
        }
    }
    flush(&mut ascii, &mut tokens);
    tokens
}

fn is_cjk(character: char) -> bool {
    matches!(
        character,
        '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EvidenceRef, ExperienceDraft, MemoryExperienceStore};
    use std::sync::Arc;

    fn scope(project: &str) -> ExperienceScope {
        ExperienceScope {
            project: Some(project.to_string()),
            ..Default::default()
        }
    }

    async fn active(
        store: &MemoryExperienceStore,
        project: &str,
        content: &str,
    ) -> ExperienceRecord {
        let candidate = store
            .create_candidate(ExperienceDraft {
                content: content.to_string(),
                scope: scope(project),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        let with_evidence = store
            .attach_evidence(
                &candidate.id,
                candidate.version,
                EvidenceRef {
                    reference: "ci".to_string(),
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
            .unwrap()
    }

    #[tokio::test]
    async fn ranks_relevant_active_records_in_scope() {
        let store = Arc::new(MemoryExperienceStore::new());
        let msrv = active(&store, "checkout", "Keep the Rust toolchain on 1.85").await;
        let unrelated = active(&store, "checkout", "Prefer tabs over spaces").await;
        let other = active(&store, "other", "Rust toolchain rule for another team").await;
        let index = LexicalExperienceIndex::new();
        index.rebuild(store.as_ref()).await.unwrap();
        let results = index
            .search(store.as_ref(), "rust toolchain", &scope("checkout"), 10)
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, msrv.id);
        assert_ne!(results[0].id, unrelated.id);
        assert_ne!(results[0].id, other.id);
    }

    #[tokio::test]
    async fn revoked_records_are_filtered_even_if_indexed() {
        let store = Arc::new(MemoryExperienceStore::new());
        let record = active(&store, "checkout", "Keep Rust 1.85").await;
        let index = LexicalExperienceIndex::new();
        index.upsert(&record).await.unwrap();
        store
            .revoke(&record.id, record.version, "done", record.revision)
            .await
            .unwrap();
        assert!(index
            .search(store.as_ref(), "rust", &scope("checkout"), 10)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn supports_cjk_terms_and_removal() {
        let store = Arc::new(MemoryExperienceStore::new());
        let record = active(&store, "checkout", "项目必须使用 Rust 1.85").await;
        let index = LexicalExperienceIndex::new();
        index.rebuild(store.as_ref()).await.unwrap();
        assert_eq!(
            index
                .search(store.as_ref(), "项目", &scope("checkout"), 10)
                .await
                .unwrap()
                .len(),
            1
        );
        index.remove(&record.id, record.version).await.unwrap();
        assert!(index
            .search(store.as_ref(), "项目", &scope("checkout"), 10)
            .await
            .unwrap()
            .is_empty());
    }
}
