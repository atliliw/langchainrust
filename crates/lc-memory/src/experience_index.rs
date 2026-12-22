//! Pluggable experience retrieval index (0.36.0).
//!
//! The index only ranks candidates. Every search re-reads the record from the
//! store and requires `Active` state plus an exact scope match, so a stale
//! index cannot serve revoked or out-of-scope experience. Hosts can plug in an
//! embedding backend by implementing [`ExperienceIndex`]; the local
//! [`LexicalExperienceIndex`] needs no model or network.

use std::collections::HashMap;
#[cfg(feature = "vectorstore-memory")]
use std::sync::Arc;
use std::sync::RwLock;

use async_trait::async_trait;
#[cfg(feature = "vectorstore-memory")]
use lc_embeddings::Embeddings;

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
    /// Rebuilds only Active records inside `scope`.
    ///
    /// Backends that call an external embedding service should override this
    /// so a rebuild never sends other teams' or revoked content out. The
    /// default delegates to [`rebuild`](Self::rebuild) for purely local
    /// indexes.
    async fn rebuild_scoped(
        &self,
        store: &dyn ExperienceStore,
        _scope: &ExperienceScope,
    ) -> Result<(), ExperienceError> {
        self.rebuild(store).await
    }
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

#[cfg(feature = "vectorstore-memory")]
/// Stored vector plus the scope it belongs to.
type EmbeddingEntry = (ExperienceScope, Vec<f32>);

/// Embedding-backed semantic index.
///
/// Vectors are held in memory; the store remains the source of truth. Search
/// re-reads every candidate and filters `Active` plus exact scope, so a stale
/// index cannot serve a revoked or out-of-scope record. Hosts must call
/// [`ExperienceIndex::upsert`] when content changes or `rebuild` after bulk
/// changes; `remove` is called on deletion.
#[cfg(feature = "vectorstore-memory")]
pub struct EmbeddingExperienceIndex<E: Embeddings> {
    embeddings: Arc<E>,
    /// Each entry keeps its scope so a scoped rebuild only replaces its own
    /// partition instead of clearing other teams' vectors.
    entries: RwLock<HashMap<(String, u64), EmbeddingEntry>>,
}

#[cfg(feature = "vectorstore-memory")]
impl<E: Embeddings> EmbeddingExperienceIndex<E> {
    /// Creates an empty index over `embeddings`.
    pub fn new(embeddings: Arc<E>) -> Self {
        Self {
            embeddings,
            entries: RwLock::new(HashMap::new()),
        }
    }

    async fn rebuild_filtered(
        &self,
        store: &dyn ExperienceStore,
        scope: Option<&ExperienceScope>,
    ) -> Result<(), ExperienceError> {
        let records = store.list_all().await?;
        let mut vectors = Vec::with_capacity(records.len());
        for record in records {
            // Never send Candidate, Invalidated or Revoked content to an
            // embedding service, and honour the host-authorized scope.
            if record.state != ExperienceState::Active {
                continue;
            }
            if let Some(scope) = scope {
                if !record.scope.matches(scope) {
                    continue;
                }
            }
            let vector = self.vector_for(&record).await?;
            vectors.push(((record.id.clone(), record.version), record.scope, vector));
        }
        let mut entries = self
            .entries
            .write()
            .map_err(|_| ExperienceError::Backend("experience index poisoned".to_string()))?;
        match scope {
            Some(scope) => {
                // Replace only this scope's partition; other teams stay indexed.
                entries.retain(|_, (stored, _)| stored != scope);
            }
            None => entries.clear(),
        }
        for (key, scope, vector) in vectors {
            entries.insert(key, (scope, vector));
        }
        Ok(())
    }

    async fn vector_for(&self, record: &ExperienceRecord) -> Result<Vec<f32>, ExperienceError> {
        self.embeddings
            .embed_query(&record.content)
            .await
            .map_err(|error| {
                ExperienceError::Backend(format!(
                    "embed experience {} v{}: {error}",
                    record.id, record.version
                ))
            })
    }
}

#[cfg(feature = "vectorstore-memory")]
#[async_trait]
impl<E: Embeddings + 'static> ExperienceIndex for EmbeddingExperienceIndex<E> {
    async fn upsert(&self, record: &ExperienceRecord) -> Result<(), ExperienceError> {
        let vector = self.vector_for(record).await?;
        self.entries
            .write()
            .map_err(|_| ExperienceError::Backend("experience index poisoned".to_string()))?
            .insert(
                (record.id.clone(), record.version),
                (record.scope.clone(), vector),
            );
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
        self.rebuild_filtered(store, None).await
    }

    async fn rebuild_scoped(
        &self,
        store: &dyn ExperienceStore,
        scope: &ExperienceScope,
    ) -> Result<(), ExperienceError> {
        self.rebuild_filtered(store, Some(scope)).await
    }

    async fn search(
        &self,
        store: &dyn ExperienceStore,
        query: &str,
        scope: &ExperienceScope,
        limit: usize,
    ) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let query_vector = self
            .embeddings
            .embed_query(query)
            .await
            .map_err(|error| ExperienceError::Backend(format!("embed query: {error}")))?;
        let query_norm = vector_norm(&query_vector);
        if query_norm == 0.0 {
            return Ok(Vec::new());
        }
        let mut ranked: Vec<(f32, String, u64)> = {
            let entries = self
                .entries
                .read()
                .map_err(|_| ExperienceError::Backend("experience index poisoned".to_string()))?;
            entries
                .iter()
                .filter_map(|((id, version), (_, vector))| {
                    let score = cosine(&query_vector, query_norm, vector);
                    (score > 0.0).then(|| (score, id.clone(), *version))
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

#[cfg(feature = "vectorstore-memory")]
fn vector_norm(vector: &[f32]) -> f32 {
    vector.iter().map(|value| value * value).sum::<f32>().sqrt()
}

#[cfg(feature = "vectorstore-memory")]
fn cosine(query: &[f32], query_norm: f32, vector: &[f32]) -> f32 {
    if query.len() != vector.len() {
        return 0.0;
    }
    let norm = vector_norm(vector);
    if norm == 0.0 {
        return 0.0;
    }
    let dot: f32 = query.iter().zip(vector).map(|(a, b)| a * b).sum();
    dot / (query_norm * norm)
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

    #[cfg(feature = "vectorstore-memory")]
    struct KeywordEmbeddings {
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[cfg(feature = "vectorstore-memory")]
    #[async_trait]
    impl lc_embeddings::Embeddings for KeywordEmbeddings {
        fn dimension(&self) -> usize {
            2
        }

        fn model_name(&self) -> &str {
            "keyword-test"
        }

        async fn embed_query(&self, text: &str) -> Result<Vec<f32>, lc_embeddings::EmbeddingError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let text = text.to_lowercase();
            let compiler = ["rust", "toolchain", "compiler", "msrv", "1.85"]
                .iter()
                .any(|keyword| text.contains(keyword));
            let cooking = ["cook", "recipe", "bread", "bake"]
                .iter()
                .any(|keyword| text.contains(keyword));
            Ok(if compiler {
                vec![1.0, 0.0]
            } else if cooking {
                vec![0.0, 1.0]
            } else {
                vec![0.0, 0.0]
            })
        }
    }

    #[cfg(feature = "vectorstore-memory")]
    #[tokio::test]
    async fn embedding_index_retrieves_similar_meaning_and_filters_revoked_records() {
        let store = Arc::new(MemoryExperienceStore::new());
        let rust = active(&store, "checkout", "Pin the Rust toolchain to 1.85.").await;
        let cooking = active(&store, "checkout", "Bake the bread for ten minutes.").await;
        active(&store, "other-team", "Other team's Rust rule.").await;
        let revoked = active(&store, "checkout", "Revoked cake recipe.").await;
        store
            .revoke(&revoked.id, revoked.version, "old", revoked.revision)
            .await
            .unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let index = EmbeddingExperienceIndex::new(Arc::new(KeywordEmbeddings {
            calls: Arc::clone(&calls),
        }));
        index
            .rebuild_scoped(store.as_ref(), &scope("checkout"))
            .await
            .unwrap();
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "only Active records in the authorized scope may be sent to embeddings"
        );

        // "compiler version" shares no tokens with "Rust toolchain", but the
        // embedding maps both to the same concept.
        let results = index
            .search(
                store.as_ref(),
                "which compiler version should I use",
                &scope("checkout"),
                10,
            )
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, rust.id);
        assert_ne!(results[0].id, cooking.id);

        // Rebuilding another scope must not remove the checkout partition.
        index
            .rebuild_scoped(store.as_ref(), &scope("other-team"))
            .await
            .unwrap();
        let after_other = index
            .search(
                store.as_ref(),
                "which compiler version should I use",
                &scope("checkout"),
                10,
            )
            .await
            .unwrap();
        assert_eq!(
            after_other.len(),
            1,
            "a scoped rebuild must leave other scopes indexed"
        );
        assert_eq!(after_other[0].id, rust.id);

        store
            .revoke(&rust.id, rust.version, "obsolete", rust.revision)
            .await
            .unwrap();
        assert!(
            index
                .search(
                    store.as_ref(),
                    "which compiler version should I use",
                    &scope("checkout"),
                    10
                )
                .await
                .unwrap()
                .is_empty(),
            "a stale vector index must not serve a revoked record"
        );
    }
}
