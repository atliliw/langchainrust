// lc-rag/src/late_chunking.rs
//! Late chunking: embed the whole document token by token first, then pool
//! along chunk boundaries (0.21.0 S5.2).
//!
//! Early (classic) chunking embeds each chunk independently, so cross-chunk
//! references ("the company", "this plan") embed without their antecedent and
//! fail to match queries phrased against the antecedent. Late chunking keeps
//! the full document in one embedding pass (preserving cross-token attention)
//! and only *pools* per chunk afterwards — the query flow is unchanged.
//!
//! Requires a token-level embedder ([`TokenLevelEmbeddings`], e.g.
//! Qwen3-Embedding / BGE-M3 / Jina v3); pooled-only models cannot implement
//! it. Best paired with large chunks (one document per pass).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use lc_embeddings::token_level::{TokenEmbedding, TokenLevelEmbeddings};
use lc_embeddings::EmbeddingError;
use lc_vector_stores::{Document, VectorStore, VectorStoreError, CHUNK_ID_SEPARATOR};

/// Configuration for late chunking.
#[derive(Debug, Clone)]
pub struct LateChunkConfig {
    /// Chunk size in bytes (chunks are byte windows over the document).
    pub chunk_size: usize,
    /// Overlap between consecutive chunks in bytes.
    pub chunk_overlap: usize,
}

impl Default for LateChunkConfig {
    fn default() -> Self {
        Self {
            chunk_size: 1024,
            chunk_overlap: 128,
        }
    }
}

impl LateChunkConfig {
    /// Creates a config with defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the chunk size in bytes.
    pub fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    /// Sets the chunk overlap in bytes.
    pub fn with_chunk_overlap(mut self, chunk_overlap: usize) -> Self {
        self.chunk_overlap = chunk_overlap;
        self
    }

    /// Validates the config: `chunk_overlap < chunk_size` (otherwise chunks
    /// would not advance).
    pub fn validate(&self) -> Result<(), EmbeddingError> {
        if self.chunk_size == 0 {
            return Err(EmbeddingError::Config(
                "late chunking: chunk_size must be > 0".to_string(),
            ));
        }
        if self.chunk_overlap >= self.chunk_size {
            return Err(EmbeddingError::Config(format!(
                "late chunking: chunk_overlap ({}) must be < chunk_size ({})",
                self.chunk_overlap, self.chunk_size
            )));
        }
        Ok(())
    }

    /// Computes the chunk byte ranges `[start, end)` over `text`.
    ///
    /// Ranges are monotonically increasing, non-empty, cover the whole
    /// document, and — 0.22.0 C6 fix — are always **snapped to UTF-8 char
    /// boundaries**. The next window starts from this window's snapped `end`
    /// (minus overlap), never from an independently snapped `start + step`:
    /// two independent snaps can leave a multi-byte character in a gap between
    /// `end` and the next `start`.
    pub fn chunk_ranges(&self, text: &str) -> Vec<(usize, usize)> {
        let text_len = text.len();
        let mut ranges = Vec::new();
        let mut start = 0usize;
        while start < text_len {
            let raw_end = (start + self.chunk_size).min(text_len);
            // Snap the window edges inward to char boundaries.
            let mut end = prev_char_boundary(text, raw_end);
            if end <= start {
                // Degenerate snap (e.g. start inside a wide char): push the
                // end forward instead so the range is never empty.
                end = next_char_boundary(text, raw_end).min(text_len);
            }
            if end <= start {
                break;
            }
            ranges.push((start, end));
            if end >= text_len {
                break;
            }
            // Derive the next start from the boundary we actually reached.
            // Snapping forward cannot pass `end` (itself a boundary), so the
            // ranges meet or overlap and never leave a byte gap.
            let next_target = end
                .saturating_sub(self.chunk_overlap)
                .max(start.saturating_add(1))
                .min(text_len);
            let next = next_char_boundary(text, next_target);
            if next <= start {
                break;
            }
            start = next;
        }
        ranges
    }
}

/// Next UTF-8 char boundary at or after `pos` (clamped to `text.len()`).
fn next_char_boundary(text: &str, pos: usize) -> usize {
    let mut p = pos.min(text.len());
    while p < text.len() && !text.is_char_boundary(p) {
        p += 1;
    }
    p
}

/// Previous UTF-8 char boundary at or before `pos`.
fn prev_char_boundary(text: &str, pos: usize) -> usize {
    let mut p = pos.min(text.len());
    while p > 0 && !text.is_char_boundary(p) {
        p -= 1;
    }
    p
}

/// One late chunk: a byte range of the original document plus its pooled,
/// L2-normalized vector.
#[derive(Debug, Clone, PartialEq)]
pub struct LateChunk {
    /// Byte range `[start, end)` of this chunk in the original document.
    pub range: (usize, usize),
    /// The chunk text (sliced from the original document).
    pub text: String,
    /// Mean-pooled, L2-normalized chunk vector.
    pub vector: Vec<f32>,
}

/// Mean-pools the token vectors whose spans intersect `[range_start, range_end)`
/// into a single L2-normalized vector.
///
/// Pure helper so the pooling math is unit-testable without an embedder.
/// Tokens spanning a boundary contribute to both sides — that is the point of
/// late chunking (context leaks across chunk borders by design). Returns
/// `Err(EmptyInput)` when no token intersects (caller-side bug, not a valid
/// chunk).
pub fn pool_tokens(
    tokens: &[TokenEmbedding],
    range_start: usize,
    range_end: usize,
) -> Result<Vec<f32>, EmbeddingError> {
    let mut pooled: Vec<f32> = Vec::new();
    let mut count = 0usize;
    for token in tokens {
        if token.span.intersects(range_start, range_end) {
            if token.vector.is_empty() || token.vector.iter().any(|v| !v.is_finite()) {
                return Err(EmbeddingError::Config(
                    "token embedding must be non-empty and finite".into(),
                ));
            }
            if count == 0 {
                pooled.resize(token.vector.len(), 0.0);
            } else if token.vector.len() != pooled.len() {
                return Err(EmbeddingError::Config(
                    "inconsistent token embedding dimensions".into(),
                ));
            }
            for (p, v) in pooled.iter_mut().zip(&token.vector) {
                *p += v;
            }
            count += 1;
        }
    }
    if count == 0 {
        return Err(EmbeddingError::EmptyInput);
    }
    for p in &mut pooled {
        *p /= count as f32;
    }
    lc_embeddings::l2_normalize(&mut pooled);
    Ok(pooled)
}

/// Runs late chunking over a whole document.
///
/// 1. one token-level embedding pass over the full text (single model call);
/// 2. slide a byte window ([`LateChunkConfig`]) over the token list;
/// 3. pool each window into a chunk vector.
///
/// Generic over the embedder (static dispatch — the [`TokenLevelEmbeddings`]
/// trait is RPITIT-based and not dyn-compatible by design; see its module docs).
pub async fn late_chunk<E: TokenLevelEmbeddings>(
    embedder: &E,
    text: &str,
    config: &LateChunkConfig,
) -> Result<Vec<LateChunk>, EmbeddingError> {
    config.validate()?;
    // Many token-level embedders reject empty input (`EmptyInput`). An empty
    // document has no chunks, and returning early still lets `late_index_in` /
    // `late_index_in_replacing` run their stale-chunk cleanup — re-indexing a
    // document that became empty must clear its previous chunks.
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let tokens = embedder.embed_tokens(text).await?;
    let mut chunks = Vec::new();
    for (start, end) in config.chunk_ranges(text) {
        let vector = pool_tokens(&tokens, start, end)?;
        chunks.push(LateChunk {
            range: (start, end),
            text: text[start..end].to_string(),
            vector,
        });
    }
    Ok(chunks)
}

/// Metadata key stamped on every chunk written by [`late_index_in`] /
/// [`late_index_in_replacing`], holding the parent document key.
///
/// Cleanup treats it as the ownership record: a document whose id merely
/// *looks* like `{parent}::{n}` (for example an unrelated document named
/// `doc::5`) is never deleted unless it also claims this parent through this
/// key. Chunks written before this marker existed lack it and are left
/// untouched by enumeration-based cleanup; remove them by passing their ids to
/// [`late_index_in_replacing`].
pub const LATE_CHUNK_PARENT_KEY: &str = "lc.late_chunk_parent";

/// Outcome of the stale-chunk cleanup step of a late-chunking ingest.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StaleCleanup {
    /// The backend enumerates its documents, so chunks left over from a
    /// previous version were found and removed.
    Enumerated {
        /// Number of stale chunk ids deleted.
        removed: usize,
        /// Documents whose id has the `{parent}::{n}` shape but that do not
        /// carry [`LATE_CHUNK_PARENT_KEY`] for this parent: an unrelated
        /// document, another parent's chunk, or a chunk written before the
        /// marker existed. They were **not** deleted — the id shape alone is
        /// not proof of ownership.
        unverified: usize,
    },
    /// The backend cannot enumerate its documents and no explicit stale ids
    /// were supplied, so no cleanup ran.
    ///
    /// Re-indexing a *shorter* document therefore leaves the tail of the
    /// previous chunk set behind. Treat this as "first writes are safe,
    /// replacement is not": on such backends use [`late_index_in_replacing`]
    /// and pass the ids returned by the previous call.
    Skipped {
        /// The backend's reason for not supporting enumeration.
        reason: String,
    },
    /// Stale ids supplied by the caller were removed.
    Explicit {
        /// Number of stale chunk ids deleted.
        removed: usize,
    },
}

/// Result of a late-chunking ingest.
///
/// Returned by [`late_index_in_report`] and [`late_index_in_replacing`] so the
/// cleanup state is part of the return value rather than only a log line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LateIndexReport {
    /// Ids written by this call, in chunk order.
    pub chunk_ids: Vec<String>,
    /// What happened to chunks from the previous version of the document.
    pub cleanup: StaleCleanup,
}

/// In-process serialization key: store instance address + parent document.
type GateKey = (String, String);

fn gate_registry() -> &'static Mutex<HashMap<GateKey, Arc<tokio::sync::Mutex<()>>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<GateKey, Arc<tokio::sync::Mutex<()>>>>> =
        OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Holds the re-index gate for one `(store instance, parent)` pair while a
/// late-chunking write runs, so concurrent re-indexes of the same parent in
/// this process serialize instead of interleaving their write/cleanup steps.
///
/// Deliberately process-local: writers in other processes still need their
/// own coordination (the store APIs used here have no cross-process
/// transaction).
struct ParentGate {
    key: GateKey,
    gate: Arc<tokio::sync::Mutex<()>>,
}

impl ParentGate {
    fn acquire(vector_store: &dyn VectorStore, parent_key: &str) -> Self {
        // The data pointer of the trait object identifies the store instance
        // for the lifetime of this process.
        let key = (
            format!("{:p}", vector_store as *const dyn VectorStore),
            parent_key.to_string(),
        );
        let gate = {
            let mut registry = gate_registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(
                registry
                    .entry(key.clone())
                    .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
            )
        };
        Self { key, gate }
    }

    async fn lock(&self) -> tokio::sync::OwnedMutexGuard<()> {
        Arc::clone(&self.gate).lock_owned().await
    }
}

impl Drop for ParentGate {
    fn drop(&mut self) {
        // Callers declare the guard after this struct, so the guard is already
        // released here. When the registry and this struct are the only owners
        // nobody holds or awaits the gate, and the entry can be dropped.
        let mut registry = gate_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if Arc::strong_count(&self.gate) == 2 {
            registry.remove(&self.key);
        }
    }
}

/// True when `id` is one of `prefix`'s late chunks (`{parent}{sep}{n}`).
fn is_late_chunk_of(id: &str, prefix: &str) -> bool {
    id.strip_prefix(prefix)
        .is_some_and(|suffix| !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()))
}

/// True when `document` carries this parent's ownership marker.
fn is_owned_by(document: &Document, parent_key: &str) -> bool {
    document
        .metadata
        .get(LATE_CHUNK_PARENT_KEY)
        .and_then(|value| value.as_str())
        == Some(parent_key)
}

/// Refuses to write chunk ids that are already occupied by a document this
/// parent does not own.
///
/// A deterministic `{parent}::{n}` id can collide with a user document that
/// happens to use that name; upserting over it would destroy the user's data.
/// An existing id carrying this parent's [`LATE_CHUNK_PARENT_KEY`] is one of our
/// own chunks and stays writable. `trusted` lists ids the caller explicitly
/// claimed through [`late_index_in_replacing`] and are therefore not checked.
///
/// This is a best-effort pre-check (another writer can still create the id
/// afterwards). An absent id reported as `Ok(None)` or as `DocumentNotFound`
/// (Elasticsearch's convention) is free. A backend that reports
/// `UnsupportedFilter` skips the check; any other fetch error aborts the ingest
/// before anything is written (fail-closed).
async fn ensure_chunk_ids_writable(
    vector_store: &dyn VectorStore,
    parent_key: &str,
    chunk_count: usize,
    trusted: &[String],
) -> Result<(), VectorStoreError> {
    let trusted: HashSet<&str> = trusted.iter().map(String::as_str).collect();
    let mut conflicts = Vec::new();
    for index in 0..chunk_count {
        let id = format!("{parent_key}{CHUNK_ID_SEPARATOR}{index}");
        if trusted.contains(id.as_str()) {
            continue;
        }
        match vector_store.get_document(&id).await {
            Ok(None) => {}
            // Elasticsearch (and other REST backends) report a missing id as
            // `DocumentNotFound` instead of `Ok(None)`; both mean "free".
            Err(VectorStoreError::DocumentNotFound(_)) => {}
            Ok(Some(document)) if is_owned_by(&document, parent_key) => {}
            Ok(Some(_)) => conflicts.push(id),
            Err(VectorStoreError::UnsupportedFilter(_)) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
    if conflicts.is_empty() {
        return Ok(());
    }
    Err(VectorStoreError::DocumentConflict(format!(
        "refusing to overwrite {} existing document(s) not owned by parent {parent_key:?}: {}; \
         rename or delete them first, or pass their ids as `stale_ids` to \
         late_index_in_replacing to claim them explicitly",
        conflicts.len(),
        conflicts.join(", ")
    )))
}

enum CleanupSource {
    Enumerated { unverified: usize },
    Explicit,
    Skipped(String),
}

/// Deletes the stale ids not present in `keep`. A missing document is the
/// desired end state (e.g. a retried replace), so it does not abort cleanup.
async fn delete_stale_chunks(
    vector_store: &dyn VectorStore,
    stale: &[String],
    keep: &[String],
) -> Result<usize, VectorStoreError> {
    let mut removed = 0;
    for id in stale {
        if keep.iter().any(|kept| kept == id) {
            continue;
        }
        match vector_store.delete_document(id).await {
            Ok(()) => removed += 1,
            Err(VectorStoreError::DocumentNotFound(_)) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(removed)
}

async fn late_index_locked<E: TokenLevelEmbeddings>(
    vector_store: &dyn VectorStore,
    embedder: &E,
    parent_key: &str,
    text: &str,
    config: &LateChunkConfig,
    stale_ids: Option<&[String]>,
) -> Result<LateIndexReport, VectorStoreError> {
    config
        .validate()
        .map_err(|e| VectorStoreError::EmbeddingError(e.to_string()))?;
    let prefix = format!("{parent_key}{CHUNK_ID_SEPARATOR}");

    // Validate caller-supplied stale ids before the expensive model pass, and
    // refuse ids from another parent instead of deleting a different
    // document's chunks by accident.
    let explicit_stale = match stale_ids {
        Some(ids) => {
            let mut stale = Vec::with_capacity(ids.len());
            for id in ids {
                if !is_late_chunk_of(id, &prefix) {
                    return Err(VectorStoreError::ConfigError(format!(
                        "stale chunk id {id:?} does not belong to parent {parent_key:?} \
                         (expected `{prefix}<index>`)"
                    )));
                }
                if !stale.contains(id) {
                    stale.push(id.clone());
                }
            }
            Some(stale)
        }
        None => None,
    };

    // Fail before the expensive model pass, and before any write, if one of the
    // deterministic chunk ids is already taken by a document we do not own.
    ensure_chunk_ids_writable(
        vector_store,
        parent_key,
        config.chunk_ranges(text).len(),
        explicit_stale.as_deref().unwrap_or(&[]),
    )
    .await?;

    let chunks = late_chunk(embedder, text, config)
        .await
        .map_err(|e| VectorStoreError::EmbeddingError(e.to_string()))?;

    let (stale, source) = match explicit_stale {
        Some(stale) => (stale, CleanupSource::Explicit),
        None => match vector_store.get_all_documents().await {
            Ok(documents) => {
                // The enumeration returns logical ids without their namespace,
                // so a tenant record and a default-namespace record can share
                // `{parent}::{n}`. Deletion targets the default namespace, so
                // verify each candidate against the default-namespace record
                // instead of trusting the enumerated copy's metadata.
                let mut candidates: HashSet<String> = HashSet::new();
                for document in documents {
                    let Some(id) = document.id else { continue };
                    if is_late_chunk_of(&id, &prefix) {
                        candidates.insert(id);
                    }
                }
                let mut stale = Vec::new();
                let mut unverified = 0usize;
                for id in candidates {
                    match vector_store.get_document(&id).await {
                        Ok(Some(document)) if is_owned_by(&document, parent_key) => stale.push(id),
                        Ok(_)
                        | Err(VectorStoreError::DocumentNotFound(_))
                        | Err(VectorStoreError::UnsupportedFilter(_)) => unverified += 1,
                        Err(e) => return Err(e),
                    }
                }
                (stale, CleanupSource::Enumerated { unverified })
            }
            // Chroma / Qdrant / Pinecone and other non-enumerable backends:
            // the write itself is still safe, only stale cleanup must be
            // skipped — and the report says so.
            Err(VectorStoreError::UnsupportedFilter(reason)) => {
                (Vec::new(), CleanupSource::Skipped(reason))
            }
            Err(e) => return Err(e),
        },
    };

    let new_ids = if chunks.is_empty() {
        Vec::new()
    } else {
        let docs: Vec<Document> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Document::new(c.text.clone())
                    .with_id(format!("{parent_key}{CHUNK_ID_SEPARATOR}{i}"))
                    .with_metadata(LATE_CHUNK_PARENT_KEY, parent_key)
            })
            .collect();
        let embeddings: Vec<Vec<f32>> = chunks.into_iter().map(|c| c.vector).collect();
        // Upsert, not add: re-indexing reuses the `{parent}::{i}` ids, and some
        // backends (Chroma's `add`, for one) keep the old row when an id
        // already exists — the reported ids would then carry stale content
        // while the stale-tail cleanup deletes the rest, silently producing a
        // half-updated index. Backends with a native upsert replace in place;
        // the trait default falls back to delete-then-add (non-atomic — see
        // `VectorStore::upsert_documents`).
        vector_store.upsert_documents(docs, embeddings).await?
    };

    let removed = delete_stale_chunks(vector_store, &stale, &new_ids).await?;
    let cleanup = match source {
        CleanupSource::Enumerated { unverified } => StaleCleanup::Enumerated {
            removed,
            unverified,
        },
        CleanupSource::Explicit => StaleCleanup::Explicit { removed },
        CleanupSource::Skipped(reason) => StaleCleanup::Skipped { reason },
    };
    Ok(LateIndexReport {
        chunk_ids: new_ids,
        cleanup,
    })
}

/// Pipeline glue (T12, v0.23): late-pool one whole document and write the
/// pooled chunks straight into any [`VectorStore`].
///
/// This closes the end-to-end path the free functions above set up but did not
/// deliver: **one token-level pass** over the full text (instead of N per-chunk
/// `embed_documents` calls), then **pool** along [`LateChunkConfig`] windows and
/// **ingest** — the stored vectors carry full-document context (cross-chunk
/// references embed with their antecedent, which is exactly why you late-chunk).
///
/// Re-indexing the same `parent_key` **replaces** its chunk set: the new chunks
/// are written with [`VectorStore::upsert_documents`] (so the reused
/// `{parent_key}::{n}` ids get the new content even on backends whose plain
/// `add_documents` keeps an existing row), then older ids that are no longer
/// produced are deleted. Ownership is decided by the
/// [`LATE_CHUNK_PARENT_KEY`] metadata marker, **not** by the id shape alone:
/// an unrelated document named `{parent_key}::{n}` is never deleted, and the
/// write refuses (`VectorStoreError::DocumentConflict`) to overwrite one that
/// already occupies a target id. Cleanup also re-reads each candidate through
/// the default-namespace lookup, so a namespaced record that happens to share
/// the logical id cannot cause a default-namespace document to be deleted.
///
/// Chunks written before the marker existed carry no marker and are left
/// untouched by this enumeration-based cleanup — remove them explicitly with
/// [`late_index_in_replacing`]. Backends with a native upsert replace in one
/// server-side operation; where the trait default falls back to
/// delete-then-add, a failed write can leave those ids missing — the error is
/// returned and re-running the ingest repairs the set.
///
/// Backends that cannot enumerate (`get_all_documents` returns
/// [`VectorStoreError::UnsupportedFilter`]) are still supported: the write goes
/// through and cleanup is skipped. This function cannot report that in its
/// `Vec<String>` return value — call [`late_index_in_report`] to see it, or
/// [`late_index_in_replacing`] to pass the previous chunk ids explicitly on
/// such backends.
///
/// Concurrent calls for the same `(store instance, parent_key)` are serialized
/// inside this process; writers in other processes must coordinate themselves.
///
/// Scope is deliberately vector-side and backend-agnostic: pair it with a BM25
/// retriever fed the same chunk texts for a hybrid index. Each stored
/// [`Document`]'s id is `{parent_key}{CHUNK_ID_SEPARATOR}{index}`, its text
/// the original windowed slice, its embedding the pooled (already
/// L2-normalized) vector. The separator is the canonical
/// [`lc_vector_stores::CHUNK_ID_SEPARATOR`] so a late-chunked index shares the
/// same `{parent}::{segment}` chunk-id shape as every other chunking backend
/// (L118 unification).
///
/// See `crates/lc-rag/examples/late_chunking.rs` for a retrieval demo.
pub async fn late_index_in<E: TokenLevelEmbeddings>(
    vector_store: &dyn VectorStore,
    embedder: &E,
    parent_key: &str,
    text: &str,
    config: &LateChunkConfig,
) -> Result<Vec<String>, VectorStoreError> {
    Ok(
        late_index_in_report(vector_store, embedder, parent_key, text, config)
            .await?
            .chunk_ids,
    )
}

/// [`late_index_in`] that also reports what happened to the previous chunk
/// set, so a skipped cleanup on a non-enumerable backend is observable in the
/// return value instead of only in a log.
pub async fn late_index_in_report<E: TokenLevelEmbeddings>(
    vector_store: &dyn VectorStore,
    embedder: &E,
    parent_key: &str,
    text: &str,
    config: &LateChunkConfig,
) -> Result<LateIndexReport, VectorStoreError> {
    let gate = ParentGate::acquire(vector_store, parent_key);
    let _guard = gate.lock().await;
    late_index_locked(vector_store, embedder, parent_key, text, config, None).await
}

/// Explicit replacement ingest for backends that cannot enumerate their
/// documents (Chroma / Qdrant / Pinecone / ...).
///
/// Pass the `chunk_ids` returned by the previous call for the same
/// `parent_key`; after the new chunks are written, every supplied id that is
/// no longer produced is deleted. `stale_ids` must all match this parent's
/// `{parent_key}::{index}` shape — ids belonging to another parent are
/// rejected with [`VectorStoreError::ConfigError`] rather than deleted.
///
/// The stale set is supplied by the caller because there is no enumerable
/// index to discover it from; passing an empty slice means "first write" and
/// removes nothing. Supplying an id is an explicit ownership claim: those ids
/// are trusted (shape-checked but not marker-checked) for both the overwrite
/// and the delete, which is how a pre-marker index is migrated. As with
/// [`late_index_in`], concurrent calls for the same `(store instance,
/// parent_key)` are serialized in-process only.
///
/// This is not a cross-backend transaction: the new chunks are written with
/// [`VectorStore::upsert_documents`], then the stale ids are deleted. If a
/// delete fails, the error is returned — the new chunks are already durable
/// and some stale ids may still be present, so retry with the same
/// `stale_ids`. If the upsert itself fails on a backend that relies on the
/// trait default's delete-then-add, the shared ids may be left missing; that
/// is reported as an error and re-running the ingest repairs the set.
pub async fn late_index_in_replacing<E: TokenLevelEmbeddings>(
    vector_store: &dyn VectorStore,
    embedder: &E,
    parent_key: &str,
    text: &str,
    config: &LateChunkConfig,
    stale_ids: &[String],
) -> Result<LateIndexReport, VectorStoreError> {
    let gate = ParentGate::acquire(vector_store, parent_key);
    let _guard = gate.lock().await;
    late_index_locked(
        vector_store,
        embedder,
        parent_key,
        text,
        config,
        Some(stale_ids),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_embeddings::token_level::{TokenEmbedding, TokenSpan};

    /// Whitespace tokenizer over fixed-size vectors — same shape as the
    /// `lc-embeddings` test mock; keeps pooling tests model-free.
    fn token_embeddings(text: &str) -> Vec<TokenEmbedding> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        for word in text.split_whitespace() {
            let start = text[cursor..]
                .find(word)
                .map(|p| cursor + p)
                .unwrap_or(cursor);
            let end = start + word.len();
            cursor = end;
            out.push(TokenEmbedding {
                span: TokenSpan::new(start, end),
                vector: vec![word.bytes().map(|b| b as f32).sum::<f32>(), 1.0],
            });
        }
        out
    }

    #[test]
    fn config_validates_overlap() {
        assert!(LateChunkConfig::new().validate().is_ok());
        let bad = LateChunkConfig {
            chunk_size: 10,
            chunk_overlap: 10,
        };
        assert!(bad.validate().is_err());
        let bad = LateChunkConfig {
            chunk_size: 0,
            chunk_overlap: 0,
        };
        assert!(bad.validate().is_err());
    }

    /// Sliding windows are monotonically increasing and cover the document.
    #[test]
    fn chunk_ranges_cover_document() {
        let config = LateChunkConfig {
            chunk_size: 10,
            chunk_overlap: 2,
        };
        // ASCII-only document of 25 bytes: boundaries are identity.
        let text_ascii = "x".repeat(25);
        let ranges = config.chunk_ranges(&text_ascii);
        // step 8: [0,10) [8,18) [16,25) — monotone, cover everything.
        assert_eq!(ranges, vec![(0, 10), (8, 18), (16, 25)]);
    }

    #[test]
    fn chunk_ranges_shorter_than_chunk_size() {
        let config = LateChunkConfig {
            chunk_size: 10,
            chunk_overlap: 2,
        };
        assert_eq!(config.chunk_ranges("xxxxx"), vec![(0, 5)]);
    }

    /// C6 fix: a CJK window edge inside a multi-byte character snaps to a
    /// char boundary — slicing `text[start..end]` never panics.
    #[test]
    fn chunk_ranges_snap_to_char_boundaries() {
        let config = LateChunkConfig {
            chunk_size: 10,
            chunk_overlap: 2,
        };
        // 6 CJK chars = 18 bytes; step 8 would slice at byte 8 (mid-char).
        let text = "你好世界天地".to_string(); // 3-byte chars, 18 bytes
        let ranges = config.chunk_ranges(&text);
        assert!(!ranges.is_empty());
        for (start, end) in &ranges {
            assert!(
                text.is_char_boundary(*start),
                "start {start} not a boundary"
            );
            assert!(text.is_char_boundary(*end), "end {end} not a boundary");
            // Slicing is the regression: this would panic before the fix.
            let _ = &text[*start..*end];
        }
        // Coverage: the last range reaches the end of the document.
        assert_eq!(ranges.last().unwrap().1, 18);
    }

    /// Pooling averages intersecting tokens and L2-normalizes the result.
    #[test]
    fn pool_rejects_invalid_intersecting_vectors() {
        let make = |start, end, vector| TokenEmbedding {
            span: TokenSpan::new(start, end),
            vector,
        };
        let tokens = vec![make(0, 1, vec![1.0, 2.0]), make(1, 2, vec![1.0])];
        assert!(pool_tokens(&tokens, 0, 2).is_err());
        assert!(pool_tokens(&[make(0, 1, vec![f32::NAN])], 0, 1).is_err());
        assert!(pool_tokens(&[make(0, 1, vec![])], 0, 1).is_err());
        let tokens = vec![make(0, 1, vec![1.0, 2.0]), make(1, 2, vec![1.0])];
        assert_eq!(pool_tokens(&tokens, 1, 2).unwrap(), vec![1.0]);
    }

    #[test]
    fn pool_tokens_averages_and_normalizes() {
        let tokens = token_embeddings("alpha beta");
        // "alpha" = [98+108+112+104+97=519, 1], "beta" = [98+101+116+97=412, 1].
        let pooled = pool_tokens(&tokens, 0, 10).unwrap();
        let mean0: f32 = (519.0 + 412.0) / 2.0;
        let norm = (mean0 * mean0 + 1.0).sqrt();
        assert!((pooled[0] - mean0 / norm).abs() < 1e-5);
        assert!((pooled[1] - 1.0 / norm).abs() < 1e-5);
        let norm_sq: f32 = pooled.iter().map(|v| v * v).sum();
        assert!((norm_sq - 1.0).abs() < 1e-5, "L2-normalized");
    }

    /// Tokens spanning a chunk boundary contribute to both chunks (late
    /// chunking's context-leak property).
    #[test]
    fn pool_tokens_boundary_leaks() {
        let tokens = token_embeddings("abcdef");
        // Chunk A covers only "abc", chunk B covers only "def", but both meet
        // at the "c"/"d" boundary; a token spanning [2, 5) intersects both.
        let spanning = vec![TokenEmbedding {
            span: TokenSpan::new(2, 5),
            vector: vec![1.0, 0.0],
        }];
        assert!(pool_tokens(&spanning, 0, 3).is_ok());
        assert!(pool_tokens(&spanning, 3, 6).is_ok());
        let _ = tokens; // whitespace tokenizer has no spanning token; boundary check above suffices
    }

    /// Pooling a range with no intersecting token is an explicit error.
    #[test]
    fn pool_tokens_empty_range_errors() {
        let tokens = token_embeddings("alpha");
        let err = pool_tokens(&tokens, 100, 200).unwrap_err();
        assert!(matches!(err, EmbeddingError::EmptyInput));
    }

    /// End-to-end with a generic (static-dispatch) embedder: one model pass,
    /// per-chunk pooled vectors, text sliced from the original document.
    #[tokio::test]
    async fn late_chunk_end_to_end() {
        struct MockTokenEmbeddings;

        impl lc_embeddings::token_level::TokenLevelEmbeddings for MockTokenEmbeddings {
            async fn embed_tokens(
                &self,
                text: &str,
            ) -> Result<Vec<TokenEmbedding>, EmbeddingError> {
                Ok(token_embeddings(text))
            }
        }

        let text = "alpha beta gamma delta epsilon";
        let config = LateChunkConfig {
            chunk_size: 16,
            chunk_overlap: 0,
        };
        let chunks = late_chunk(&MockTokenEmbeddings, text, &config)
            .await
            .unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "alpha beta gamma");
        assert_eq!(chunks[1].text, " delta epsilon");
        // Each chunk vector is L2-normalized.
        for chunk in &chunks {
            let norm_sq: f32 = chunk.vector.iter().map(|v| v * v).sum();
            assert!((norm_sq - 1.0).abs() < 1e-4);
        }
        // The second chunk is pooled from "delta"/"epsilon" only.
        let delta_sum = b"delta".iter().map(|b| *b as f32).sum::<f32>();
        let eps_sum: f32 = b"epsilon".iter().map(|b| *b as f32).sum();
        let mean = (delta_sum + eps_sum) / 2.0;
        let norm = (mean * mean + 1.0f32).sqrt();
        assert!((chunks[1].vector[0] - mean / norm).abs() < 1e-4);
    }

    /// Invalid config fails fast before any model call.
    #[tokio::test]
    async fn late_chunk_rejects_invalid_config() {
        struct MockTokenEmbeddings;

        impl lc_embeddings::token_level::TokenLevelEmbeddings for MockTokenEmbeddings {
            async fn embed_tokens(
                &self,
                _text: &str,
            ) -> Result<Vec<TokenEmbedding>, EmbeddingError> {
                Ok(Vec::new())
            }
        }
        let config = LateChunkConfig {
            chunk_size: 8,
            chunk_overlap: 8,
        };
        let err = late_chunk(&MockTokenEmbeddings, "text", &config)
            .await
            .unwrap_err();
        assert!(matches!(err, EmbeddingError::Config(_)));
    }

    /// T12 glue: `late_index_in` writes correctly-id'd, pooled chunks into a
    /// plain vector backend, and the store round-trips them back on search.
    #[tokio::test]
    async fn late_index_in_ingests_pooled_chunks() {
        struct MockTokenEmbeddings;

        impl lc_embeddings::token_level::TokenLevelEmbeddings for MockTokenEmbeddings {
            async fn embed_tokens(
                &self,
                text: &str,
            ) -> Result<Vec<TokenEmbedding>, EmbeddingError> {
                Ok(token_embeddings(text))
            }
        }

        let store = lc_vector_stores::InMemoryVectorStore::new();
        let text = "alpha beta gamma delta epsilon";
        let config = LateChunkConfig {
            chunk_size: 16,
            chunk_overlap: 0,
        };
        let ids = late_index_in(&store, &MockTokenEmbeddings, "doc", text, &config)
            .await
            .unwrap();
        // One whole-document pass → two pooled chunks, deterministically id'd
        // with the canonical `::` separator (L118 unification).
        assert_eq!(ids, vec!["doc::0".to_string(), "doc::1".to_string()]);

        // The pooled vectors are actually retrievable through the same backend.
        let hits = store.similarity_search(&[1.0, 1.0], 2).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert!(
            hits.iter()
                .any(|h| h.document.content == "alpha beta gamma")
                && hits.iter().any(|h| h.document.content == " delta epsilon")
        );

        // A degenerate doc (empty embedder output → no chunks) is a clean no-op.
        struct EmptyEmbeddings;
        impl lc_embeddings::token_level::TokenLevelEmbeddings for EmptyEmbeddings {
            async fn embed_tokens(
                &self,
                _text: &str,
            ) -> Result<Vec<TokenEmbedding>, EmbeddingError> {
                Ok(Vec::new())
            }
        }
        let ids = late_index_in(&store, &EmptyEmbeddings, "empty", "", &config)
            .await
            .unwrap();
        assert!(ids.is_empty());
    }
}

#[cfg(test)]
mod multibyte_coverage_tests {
    use super::*;

    fn assert_covered(text: &str, chunk_size: usize, overlap: usize) {
        let config = LateChunkConfig {
            chunk_size,
            chunk_overlap: overlap,
        };
        let ranges = config.chunk_ranges(text);
        assert!(!ranges.is_empty(), "no ranges for {text:?}");
        assert_eq!(ranges[0].0, 0, "first range must start at 0");
        assert_eq!(
            ranges.last().unwrap().1,
            text.len(),
            "last range must reach the end"
        );
        for pair in ranges.windows(2) {
            assert!(
                pair[1].0 <= pair[0].1,
                "gap between {:?} and {:?} in {text:?}",
                pair[0],
                pair[1]
            );
        }
        let joined: String = ranges
            .iter()
            .map(|(start, end)| &text[*start..*end])
            .collect();
        if overlap == 0 {
            assert_eq!(joined, text, "chunk texts must cover the document");
        }
    }

    #[test]
    fn cjk_and_emoji_are_fully_covered() {
        assert_covered("a中b", 2, 0);
        assert_covered("😀x😀", 2, 0);
        assert_covered("中文字符测试", 3, 0);
        assert_covered("中文字符测试", 4, 1);
        assert_covered("a😀中b文", 3, 1);
        assert_covered("a😀中b文", 5, 2);
    }
}

#[cfg(test)]
mod reindex_tests {
    use super::*;

    struct MockEmbeddings;

    impl lc_embeddings::token_level::TokenLevelEmbeddings for MockEmbeddings {
        async fn embed_tokens(&self, text: &str) -> Result<Vec<TokenEmbedding>, EmbeddingError> {
            let mut out = Vec::new();
            for (index, ch) in text.char_indices() {
                out.push(TokenEmbedding {
                    span: lc_embeddings::token_level::TokenSpan::new(index, index + ch.len_utf8()),
                    vector: vec![1.0, 0.0],
                });
            }
            Ok(out)
        }
    }

    #[tokio::test]
    async fn reindexing_a_parent_drops_its_old_chunks() {
        let store = lc_vector_stores::InMemoryVectorStore::new();
        let config = LateChunkConfig {
            chunk_size: 2,
            chunk_overlap: 0,
        };

        let first = late_index_in(&store, &MockEmbeddings, "doc", "abcdef", &config)
            .await
            .unwrap();
        assert_eq!(first.len(), 3);

        let second = late_index_in(&store, &MockEmbeddings, "doc", "ab", &config)
            .await
            .unwrap();
        assert_eq!(second, vec!["doc::0".to_string()]);

        let documents = store.get_all_documents().await.unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].id.as_deref(), Some("doc::0"));

        // Re-indexing an empty document clears the previous chunk set.
        let empty = late_index_in(&store, &MockEmbeddings, "doc", "", &config)
            .await
            .unwrap();
        assert!(empty.is_empty());
        assert!(store.get_all_documents().await.unwrap().is_empty());
    }

    /// Regression: an unrelated document whose id merely matches the
    /// `{parent}::{n}` shape (`doc::5`) must survive cleanup. Only documents
    /// carrying this parent's ownership marker are treated as old chunks.
    #[tokio::test]
    async fn unrelated_document_with_chunk_shaped_id_survives_cleanup() {
        let store = lc_vector_stores::InMemoryVectorStore::new();
        store
            .add_documents(
                vec![Document::new("not a chunk").with_id("doc::5")],
                vec![vec![1.0, 0.0]],
            )
            .await
            .unwrap();

        let config = LateChunkConfig {
            chunk_size: 2,
            chunk_overlap: 0,
        };

        let report = late_index_in_report(&store, &MockEmbeddings, "doc", "abcdef", &config)
            .await
            .unwrap();
        assert_eq!(report.chunk_ids, vec!["doc::0", "doc::1", "doc::2"]);
        match &report.cleanup {
            StaleCleanup::Enumerated {
                removed,
                unverified,
            } => {
                assert_eq!(*removed, 0);
                assert_eq!(*unverified, 1, "doc::5 matches the shape but is not ours");
            }
            other => panic!("expected Enumerated cleanup, got {other:?}"),
        }
        assert!(store.get_document("doc::5").await.unwrap().is_some());

        // Re-indexing shorter removes only our own marked chunks.
        late_index_in(&store, &MockEmbeddings, "doc", "ab", &config)
            .await
            .unwrap();
        assert!(store.get_document("doc::5").await.unwrap().is_some());
        assert!(store.get_document("doc::0").await.unwrap().is_some());
        assert!(store.get_document("doc::1").await.unwrap().is_none());
        assert!(store.get_document("doc::2").await.unwrap().is_none());
    }

    /// A tenant record sharing the logical id `doc::5` (and even carrying this
    /// parent's marker) must not make cleanup delete the *default-namespace*
    /// document at that id: enumeration loses the namespace, deletion does not.
    #[tokio::test]
    async fn cleanup_ignores_tenant_chunk_with_the_same_logical_id() {
        let store = lc_vector_stores::InMemoryVectorStore::new();
        store
            .add_documents(
                vec![Document::new("default independent").with_id("doc::5")],
                vec![vec![1.0, 0.0]],
            )
            .await
            .unwrap();
        store
            .add_documents_in_namespace(
                vec![Document::new("tenant chunk")
                    .with_id("doc::5")
                    .with_metadata(LATE_CHUNK_PARENT_KEY, "doc")],
                vec![vec![1.0, 0.0]],
                "tenant",
            )
            .await
            .unwrap();

        let config = LateChunkConfig {
            chunk_size: 2,
            chunk_overlap: 0,
        };
        let report = late_index_in_report(&store, &MockEmbeddings, "doc", "abcdef", &config)
            .await
            .unwrap();
        assert_eq!(report.chunk_ids.len(), 3);
        assert!(matches!(
            report.cleanup,
            StaleCleanup::Enumerated { removed: 0, .. }
        ));

        assert_eq!(
            store.get_document("doc::5").await.unwrap().unwrap().content,
            "default independent"
        );
        let tenant_hits = store
            .search_in_namespace(&[1.0, 0.0], 10, "tenant")
            .await
            .unwrap();
        assert_eq!(tenant_hits.len(), 1);
        assert_eq!(tenant_hits[0].document.content, "tenant chunk");
    }

    /// Writing new chunks must not clobber a document that already owns a
    /// target id: the ingest fails before any write instead.
    #[tokio::test]
    async fn existing_unowned_document_at_a_chunk_id_blocks_the_write() {
        let store = lc_vector_stores::InMemoryVectorStore::new();
        store
            .add_documents(
                vec![Document::new("user document").with_id("doc::0")],
                vec![vec![1.0, 0.0]],
            )
            .await
            .unwrap();

        let config = LateChunkConfig {
            chunk_size: 2,
            chunk_overlap: 0,
        };
        let err = late_index_in(&store, &MockEmbeddings, "doc", "abcdef", &config)
            .await
            .unwrap_err();
        assert!(
            matches!(err, VectorStoreError::DocumentConflict(_)),
            "expected DocumentConflict, got {err:?}"
        );

        assert_eq!(store.count().await, 1, "nothing may be written");
        assert_eq!(
            store.get_document("doc::0").await.unwrap().unwrap().content,
            "user document"
        );
        assert!(store.get_document("doc::1").await.unwrap().is_none());
    }

    /// Explicit stale ids are the caller's ownership claim, which is how a
    /// pre-marker index is migrated: the id becomes writable and replaceable.
    #[tokio::test]
    async fn explicit_stale_ids_claim_the_id_for_replacement() {
        let store = lc_vector_stores::InMemoryVectorStore::new();
        store
            .add_documents(
                vec![Document::new("legacy chunk").with_id("doc::0")],
                vec![vec![1.0, 0.0]],
            )
            .await
            .unwrap();

        let config = LateChunkConfig {
            chunk_size: 2,
            chunk_overlap: 0,
        };
        let report = late_index_in_replacing(
            &store,
            &MockEmbeddings,
            "doc",
            "ab",
            &config,
            &["doc::0".to_string()],
        )
        .await
        .unwrap();
        assert_eq!(report.chunk_ids, vec!["doc::0"]);
        let stored = store.get_document("doc::0").await.unwrap().unwrap();
        assert_eq!(stored.content, "ab");
        assert_eq!(
            stored
                .metadata
                .get(LATE_CHUNK_PARENT_KEY)
                .and_then(|value| value.as_str()),
            Some("doc")
        );
    }

    /// A token-level embedder that rejects empty input, like many real models.
    struct EmptyRejectingEmbeddings;

    impl TokenLevelEmbeddings for EmptyRejectingEmbeddings {
        async fn embed_tokens(&self, text: &str) -> Result<Vec<TokenEmbedding>, EmbeddingError> {
            if text.is_empty() {
                return Err(EmbeddingError::EmptyInput);
            }
            Ok(text
                .char_indices()
                .map(|(index, ch)| TokenEmbedding {
                    span: lc_embeddings::token_level::TokenSpan::new(index, index + ch.len_utf8()),
                    vector: vec![1.0, 0.0],
                })
                .collect())
        }
    }

    /// Re-indexing an emptied document must clear its previous chunks even when
    /// the embedder rejects empty input: `late_chunk` short-circuits before the
    /// model call for empty text.
    #[tokio::test]
    async fn emptying_a_document_clears_old_chunks_even_if_the_embedder_rejects_empty_input() {
        let store = lc_vector_stores::InMemoryVectorStore::new();
        let config = LateChunkConfig {
            chunk_size: 2,
            chunk_overlap: 0,
        };

        let ids = late_index_in(&store, &EmptyRejectingEmbeddings, "doc", "abcdef", &config)
            .await
            .unwrap();
        assert_eq!(ids.len(), 3);

        let cleared = late_index_in(&store, &EmptyRejectingEmbeddings, "doc", "", &config)
            .await
            .unwrap();
        assert!(cleared.is_empty());
        assert!(store.get_all_documents().await.unwrap().is_empty());
    }
}

#[cfg(test)]
mod backend_capability_tests {
    use super::*;
    use async_trait::async_trait;
    use lc_vector_stores::{InMemoryVectorStore, SearchResult};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// One token per character, all identical vectors — enough for pooling.
    struct CharEmbeddings;

    impl TokenLevelEmbeddings for CharEmbeddings {
        async fn embed_tokens(&self, text: &str) -> Result<Vec<TokenEmbedding>, EmbeddingError> {
            Ok(text
                .char_indices()
                .map(|(index, ch)| TokenEmbedding {
                    span: lc_embeddings::token_level::TokenSpan::new(index, index + ch.len_utf8()),
                    vector: vec![1.0, 0.0],
                })
                .collect())
        }
    }

    /// A backend that deliberately does **not** override `get_all_documents`,
    /// emulating Chroma / Qdrant / Pinecone.
    struct NonEnumerableStore {
        inner: InMemoryVectorStore,
    }

    #[async_trait]
    impl VectorStore for NonEnumerableStore {
        async fn add_documents(
            &self,
            documents: Vec<Document>,
            embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            self.inner.add_documents(documents, embeddings).await
        }

        async fn similarity_search(
            &self,
            query_embedding: &[f32],
            k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            self.inner.similarity_search(query_embedding, k).await
        }

        async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
            self.inner.get_document(id).await
        }

        async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            self.inner.get_embedding(id).await
        }

        async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
            self.inner.delete_document(id).await
        }

        async fn count(&self) -> usize {
            self.inner.count().await
        }

        async fn clear(&self) -> Result<(), VectorStoreError> {
            self.inner.clear().await
        }
        // `get_all_documents` keeps the trait default (`UnsupportedFilter`).
    }

    fn small_chunks() -> LateChunkConfig {
        LateChunkConfig {
            chunk_size: 2,
            chunk_overlap: 0,
        }
    }

    /// Regression: a non-enumerable backend still accepts a first write; the
    /// skipped cleanup is reported instead of failing the call.
    #[tokio::test]
    async fn first_write_works_without_enumeration_and_reports_skipped_cleanup() {
        let store = NonEnumerableStore {
            inner: InMemoryVectorStore::new(),
        };

        let report =
            late_index_in_report(&store, &CharEmbeddings, "doc", "abcdef", &small_chunks())
                .await
                .unwrap();
        assert_eq!(report.chunk_ids, vec!["doc::0", "doc::1", "doc::2"]);
        match &report.cleanup {
            StaleCleanup::Skipped { reason } => {
                assert!(
                    reason.contains("enumeration"),
                    "unexpected reason: {reason}"
                );
            }
            other => panic!("expected Skipped cleanup, got {other:?}"),
        }
        assert_eq!(store.count().await, 3);
    }

    /// Explicit replacement on a non-enumerable backend: the caller passes the
    /// previous ids, and the shorter new chunk set drops the old tail.
    #[tokio::test]
    async fn replacing_deletes_previous_ids_without_enumeration() {
        let store = NonEnumerableStore {
            inner: InMemoryVectorStore::new(),
        };

        let first = late_index_in_replacing(
            &store,
            &CharEmbeddings,
            "doc",
            "abcdef",
            &small_chunks(),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(first.chunk_ids, vec!["doc::0", "doc::1", "doc::2"]);
        assert_eq!(first.cleanup, StaleCleanup::Explicit { removed: 0 });

        let second = late_index_in_replacing(
            &store,
            &CharEmbeddings,
            "doc",
            "ab",
            &small_chunks(),
            &first.chunk_ids,
        )
        .await
        .unwrap();
        assert_eq!(second.chunk_ids, vec!["doc::0"]);
        assert_eq!(second.cleanup, StaleCleanup::Explicit { removed: 2 });
        assert_eq!(store.count().await, 1);
        assert!(store.get_document("doc::1").await.unwrap().is_none());
        assert!(store.get_document("doc::2").await.unwrap().is_none());
    }

    /// Stale ids from another parent are rejected up front — a typo must not
    /// delete a different document's chunks.
    #[tokio::test]
    async fn replacing_rejects_ids_from_another_parent() {
        let store = NonEnumerableStore {
            inner: InMemoryVectorStore::new(),
        };
        let err = late_index_in_replacing(
            &store,
            &CharEmbeddings,
            "doc",
            "ab",
            &small_chunks(),
            &["other::0".to_string()],
        )
        .await
        .unwrap_err();
        assert!(matches!(err, VectorStoreError::ConfigError(_)));
        assert_eq!(store.count().await, 0, "nothing may be written or deleted");
    }

    /// Emulates Elasticsearch's convention: an absent id is reported as
    /// `DocumentNotFound` rather than `Ok(None)`.
    struct NotFoundOnMissingStore {
        inner: InMemoryVectorStore,
    }

    #[async_trait]
    impl VectorStore for NotFoundOnMissingStore {
        async fn add_documents(
            &self,
            documents: Vec<Document>,
            embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            self.inner.add_documents(documents, embeddings).await
        }

        async fn similarity_search(
            &self,
            query_embedding: &[f32],
            k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            self.inner.similarity_search(query_embedding, k).await
        }

        async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
            match self.inner.get_document(id).await? {
                Some(document) => Ok(Some(document)),
                None => Err(VectorStoreError::DocumentNotFound(id.to_string())),
            }
        }

        async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            self.inner.get_embedding(id).await
        }

        async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
            self.inner.delete_document(id).await
        }

        async fn count(&self) -> usize {
            self.inner.count().await
        }

        async fn clear(&self) -> Result<(), VectorStoreError> {
            self.inner.clear().await
        }
    }

    /// Regression: the ownership pre-check must treat `DocumentNotFound` like
    /// `Ok(None)`, otherwise Elasticsearch's first write is aborted.
    #[tokio::test]
    async fn first_write_works_when_missing_ids_are_reported_as_document_not_found() {
        let store = NotFoundOnMissingStore {
            inner: InMemoryVectorStore::new(),
        };
        let report =
            late_index_in_report(&store, &CharEmbeddings, "doc", "abcdef", &small_chunks())
                .await
                .unwrap();
        assert_eq!(report.chunk_ids, vec!["doc::0", "doc::1", "doc::2"]);
        assert_eq!(store.count().await, 3);
    }

    /// Counts overlapping `add_documents` calls so a missing parent gate shows
    /// up as `max_in_flight == 2`.
    struct ConcurrencyProbeStore {
        inner: InMemoryVectorStore,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    #[async_trait]
    impl VectorStore for ConcurrencyProbeStore {
        async fn add_documents(
            &self,
            documents: Vec<Document>,
            embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let result = self.inner.add_documents(documents, embeddings).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }

        async fn similarity_search(
            &self,
            query_embedding: &[f32],
            k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            self.inner.similarity_search(query_embedding, k).await
        }

        async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
            self.inner.get_all_documents().await
        }

        async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
            self.inner.get_document(id).await
        }

        async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            self.inner.get_embedding(id).await
        }

        async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
            self.inner.delete_document(id).await
        }

        async fn count(&self) -> usize {
            self.inner.count().await
        }

        async fn clear(&self) -> Result<(), VectorStoreError> {
            self.inner.clear().await
        }
    }

    /// Mimics a backend whose `add_documents` never overwrites an existing id
    /// (Chroma's `add` endpoint). `upsert_documents` is left to the trait
    /// default (delete-then-add).
    #[derive(Default)]
    struct FirstWriteWinsStore {
        records: Mutex<HashMap<String, (Document, Vec<f32>)>>,
    }

    #[async_trait]
    impl VectorStore for FirstWriteWinsStore {
        async fn add_documents(
            &self,
            documents: Vec<Document>,
            embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            if documents.len() != embeddings.len() {
                return Err(VectorStoreError::StorageError(
                    "document count and embedding count mismatch".to_string(),
                ));
            }
            let mut records = self.records.lock().unwrap();
            let mut ids = Vec::with_capacity(documents.len());
            for (document, embedding) in documents.into_iter().zip(embeddings) {
                let id = document.id.clone().unwrap_or_default();
                // First write wins: an existing row is NOT replaced.
                records.entry(id.clone()).or_insert((document, embedding));
                ids.push(id);
            }
            Ok(ids)
        }

        async fn similarity_search(
            &self,
            _query_embedding: &[f32],
            _k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            Ok(Vec::new())
        }

        async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
            Ok(self
                .records
                .lock()
                .unwrap()
                .values()
                .map(|(document, _)| document.clone())
                .collect())
        }

        async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
            Ok(self
                .records
                .lock()
                .unwrap()
                .get(id)
                .map(|(document, _)| document.clone()))
        }

        async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            Ok(self
                .records
                .lock()
                .unwrap()
                .get(id)
                .map(|(_, embedding)| embedding.clone()))
        }

        async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
            self.records.lock().unwrap().remove(id);
            Ok(())
        }

        async fn count(&self) -> usize {
            self.records.lock().unwrap().len()
        }

        async fn clear(&self) -> Result<(), VectorStoreError> {
            self.records.lock().unwrap().clear();
            Ok(())
        }
    }

    /// Regression: re-indexing must replace the content behind reused ids even
    /// when the backend's `add_documents` keeps the existing row.
    #[tokio::test]
    async fn reindex_replaces_content_when_add_does_not_overwrite() {
        let store = FirstWriteWinsStore::default();
        let config = small_chunks();

        let first = late_index_in(&store, &CharEmbeddings, "doc", "abcdef", &config)
            .await
            .unwrap();
        assert_eq!(first, vec!["doc::0", "doc::1", "doc::2"]);

        // A plain `add_documents` write would leave "ab" at doc::0 while the
        // stale-tail cleanup removed doc::1/2 — a half-updated index reported
        // as success. The upsert write must replace doc::0's content.
        let second = late_index_in(&store, &CharEmbeddings, "doc", "xy", &config)
            .await
            .unwrap();
        assert_eq!(second, vec!["doc::0"]);
        assert_eq!(
            store.get_document("doc::0").await.unwrap().unwrap().content,
            "xy"
        );
        assert_eq!(store.count().await, 1);
    }

    #[tokio::test]
    async fn concurrent_reindex_of_the_same_parent_is_serialized() {
        let store = Arc::new(ConcurrencyProbeStore {
            inner: InMemoryVectorStore::new(),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
        });
        let embedder = CharEmbeddings;
        let config = small_chunks();

        let first = late_index_in(store.as_ref(), &embedder, "doc", "abcdef", &config);
        let second = late_index_in(store.as_ref(), &embedder, "doc", "abcdef", &config);
        let (first, second) = tokio::join!(first, second);
        first.unwrap();
        second.unwrap();

        assert_eq!(
            store.max_in_flight.load(Ordering::SeqCst),
            1,
            "concurrent re-indexes of the same parent must not interleave"
        );
        assert_eq!(store.count().await, 3);
    }
}
