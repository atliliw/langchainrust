// lc-rag/src/sentence_window.rs
//! SentenceWindowRetriever — "small chunk matches, surrounding context returned"
//!
//! Classic RAG tension: a small match unit (e.g. a single sentence) is precise
//! but too little context for the LLM, while a large unit has full context but
//! poor match locality. Sentence-window retrieval resolves both: **match** on
//! single sentences (precise), but **return** the matched sentence plus `window`
//! surrounding sentences from the same document (full context).
//!
//! This contrasts with [`ParentDocumentRetriever`](crate::parent_document),
//! which returns the entire parent document on any leaf hit — here only a bounded
//! local neighbourhood is returned, so a precise match does not drown the model
//! in unrelated document content.

use async_trait::async_trait;
use lc_vector_stores::{Document, SearchResult};
use std::collections::HashMap;

use crate::retriever::{RetrieverError, RetrieverTrait};

/// A sentence plus enough provenance to expand it into a context window.
struct SentenceRef {
    /// Index (into `self.documents`) of the source document.
    doc_index: usize,
    /// The sentence, as indexed for matching.
    sentence: String,
}

/// Sentence-window retriever.
///
/// Ingests full documents (split into sentences for matching); a query that hits
/// a sentence returns that sentence together with up to `window` neighbouring
/// sentences from the same document.
pub struct SentenceWindowRetriever {
    /// Source documents, kept so a window can carry the original id/metadata.
    documents: Vec<Document>,
    sentences: Vec<SentenceRef>,
    /// Number of sentences to return on each side of a match (inclusive window
    /// is `2*window + 1` sentences).
    window: usize,
    /// Maximum hits considered before windowing (each expands to a window).
    top_k: usize,
}

impl Default for SentenceWindowRetriever {
    fn default() -> Self {
        Self::new()
    }
}

impl SentenceWindowRetriever {
    /// Create an empty retriever with a default window of 2 sentences per side.
    pub fn new() -> Self {
        Self {
            documents: Vec::new(),
            sentences: Vec::new(),
            window: 2,
            top_k: 3,
        }
    }

    /// Set how many sentences to include on each side of a match (`default: 2`).
    pub fn with_window(mut self, window: usize) -> Self {
        self.window = window;
        self
    }

    /// Set the number of matching sentences expanded into windows (`default: 3`).
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Build a retriever directly from full documents.
    ///
    /// Each document is split into sentences for matching; the same sentences
    /// stay grouped by their source document so a hit can be expanded back into
    /// local context. Equivalent to constructing empty + filling the index, but
    /// available as a real public construction path.
    pub fn from_documents(documents: Vec<Document>) -> Self {
        let mut sources = Vec::with_capacity(documents.len());
        let mut sentences = Vec::new();
        for (doc_index, document) in documents.into_iter().enumerate() {
            sentences.extend(
                split_sentences(&document.content)
                    .into_iter()
                    .map(|sentence| SentenceRef {
                        doc_index,
                        sentence,
                    }),
            );
            sources.push(document);
        }
        Self {
            documents: sources,
            sentences,
            ..Self::new()
        }
    }

    /// Number of indexed sentences.
    pub fn sentence_count(&self) -> usize {
        self.sentences.len()
    }
}

/// A cheap, deterministic sentence splitter. Terminates at the classic sentence
/// punctuators plus CJK full stops; newlines also break sentences.
fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        current.push(ch);
        if matches!(ch, '.' | '!' | '?' | '。' | '！' | '？' | '\n') {
            let sentence = current.trim().to_string();
            if !sentence.is_empty() {
                out.push(sentence);
            }
            current.clear();
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Simple TF scoring of a sentence against the query's whitespace terms.
fn score_sentence(query: &str, sentence: &str) -> f32 {
    let sentence_lower = sentence.to_lowercase();
    query
        .split_whitespace()
        .filter(|t| t.len() > 1)
        .map(|t| sentence_lower.matches(&t.to_lowercase()).count() as f32)
        .sum()
}

/// Expand a matched sentence index (into `self.sentences`) into the windowed
/// context text drawn from the same source document.
fn build_window(sentence_index: usize, sentences: &[SentenceRef], window: usize) -> String {
    let doc_index = sentences[sentence_index].doc_index;
    // Find the range of this document's sentences containing `sentence_index`.
    let mut start = sentence_index;
    while start > 0 && sentences[start - 1].doc_index == doc_index {
        start -= 1;
    }
    let mut end = sentence_index + 1;
    while end < sentences.len() && sentences[end].doc_index == doc_index {
        end += 1;
    }
    // `saturating_add(0)` below was a no-op; `start` is bounded by the earlier `start -= 1`
    // decrements, so plain `start.max(...)` is exactly equivalent (the removed
    // `lo.max(start)` line was a no-op: `lo` is derived from `start.max(...)`, so
    // `lo >= start` always, making it dead -- §3.2).
    let lo = start.max(sentence_index.saturating_sub(window));
    // `sentence_index + 1 + window` overflowed for absurd window values
    // (e.g. `usize::MAX`) before the slice clamp could run.
    let hi = sentence_index
        .saturating_add(1)
        .saturating_add(window)
        .min(end);
    sentences[lo..hi]
        .iter()
        .map(|s| s.sentence.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

impl SentenceWindowRetriever {
    /// Score every sentence, pick the top `top_k`, and expand each into its
    /// windowed context. The result carries the hit sentence's relevance score
    /// and the source document's id/metadata.
    fn windowed_results(&self, query: &str, k: usize) -> Vec<SearchResult> {
        // `k == 0` must return nothing (crate-wide retriever contract). The
        // limit test below runs after the first push, so without this guard it
        // returned one document for `retrieve(q, 0)`.
        if k == 0 || self.top_k == 0 || self.sentences.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(usize, f32)> = self
            .sentences
            .iter()
            .enumerate()
            .map(|(i, s)| (i, score_sentence(query, &s.sentence)))
            .collect();
        // Stable by sentence position: equal scores keep earlier sentences first,
        // so results are deterministic for the same index.
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut seen_docs: HashMap<usize, usize> = HashMap::new(); // doc_index -> seq
        let mut results: Vec<SearchResult> = Vec::new();
        for (sentence_index, score) in scored {
            if score <= 0.0 {
                break;
            }
            let doc_index = self.sentences[sentence_index].doc_index;
            // Avoid returning the same source document more than once per query.
            if seen_docs.contains_key(&doc_index) {
                continue;
            }
            let _ = seen_docs.entry(doc_index).or_insert(0);
            let context = build_window(sentence_index, &self.sentences, self.window);
            let source = &self.documents[doc_index];
            results.push(SearchResult {
                // The returned content is the window, but provenance belongs to
                // the source document: callers need its id, title and business
                // metadata to cite/re-fetch it.
                document: Document {
                    content: context,
                    metadata: source.metadata.clone(),
                    id: source.id.clone(),
                },
                score,
            });
            if results.len() >= k.min(self.top_k) {
                break;
            }
        }
        results
    }
}

#[async_trait]
impl RetrieverTrait for SentenceWindowRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
        // 0.26.0 (MEDIUM): the old `k.max(self.top_k)` cancelled the `min` inside
        // `windowed_results`, so the caller's `k` never took effect — `retrieve(q,1)`
        // returned `top_k` rows and `retrieve(q,10)` was silently clamped to
        // `top_k`. The intended semantics is `min(k, top_k)`: respect the caller's
        // request, bounded by the configured cap. Pass `k` through untouched and
        // let `windowed_results` clamp.
        Ok(self
            .windowed_results(query, k)
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    async fn retrieve_with_scores(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        // Each window carries the relevance score of the sentence that matched
        // it (deduplicated per source document), so callers can rank/filter.
        Ok(self.windowed_results(query, k))
    }

    async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
        // `RetrieverTrait::add_documents` takes `&self`; SentenceWindowRetriever
        // therefore mutates via interior storage would need a lock. To stay a plain
        // value retriever it is built by constructor and exposed read-only; adding a
        // live ingest path keeps this trait signature and is documented as adding to
        // the *current* instance only.
        Err(RetrieverError::OperationNotSupported(
            "SentenceWindowRetriever is immutable after construction; pass a pre-built index"
                .into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_docs() -> Vec<Document> {
        vec![
            Document::new(
                "Rust is a systems programming language. \
                 It focuses on safety and performance. \
                 Ownership is its defining feature. \
                 The Zebra is an African equid mammal.",
            ),
            Document::new(
                "Python is a high-level language. \
                 It emphasizes readable code. \
                 The moon is a natural satellite. \
                 Zebras live in herds on grasslands.",
            ),
        ]
    }

    /// Build a retriever over the sample docs via the public constructor path.
    fn built_retriever() -> SentenceWindowRetriever {
        SentenceWindowRetriever::from_documents(sample_docs())
            .with_window(1)
            .with_top_k(2)
    }

    #[test]
    fn splits_sentences() {
        let s = split_sentences("Hello world. Second sentence! Third？\nNext line.");
        assert!(
            s.len() >= 4,
            "should split on . ! ？ and newline, got {s:?}"
        );
        assert_eq!(s[0], "Hello world.");
    }

    #[test]
    fn match_on_sentence_returns_window_context() {
        let r = built_retriever();
        // "herds" appears only in the last sentence of the second document; the
        // window must pull the surrounding sentence(s) into the returned context.
        let docs = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(r.retrieve("herds", 1))
            .unwrap();
        assert_eq!(docs.len(), 1, "docs: {:?}", docs[0].content);
        assert!(
            docs[0].content.contains("Zebras"),
            "match sentence must be present"
        );
        // The window returns more than the single matching sentence (neighbour
        // "The moon is a natural satellite." on the left) and stays bounded to
        // that document.
        assert!(
            docs[0].content.contains("moon"),
            "window must include the neighbour sentence: {}",
            docs[0].content
        );
        assert!(
            !docs[0].content.contains("Rust is a systems"),
            "context must stay within the source document: {}",
            docs[0].content
        );
    }

    /// A returned window keeps the source document's id/metadata and carries
    /// the matched sentence's score instead of a constant 1.0.
    #[test]
    fn window_keeps_provenance_and_real_score() {
        let docs = vec![
            Document::new("Rust is fast. Zebra zebra zebra lives here. Rust is safe.")
                .with_id("doc-1")
                .with_metadata("title", "animals"),
            Document::new("Python is slow. Nothing relevant here.").with_id("doc-2"),
        ];
        let r = SentenceWindowRetriever::from_documents(docs)
            .with_window(0)
            .with_top_k(2);
        let results = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(r.retrieve_with_scores("zebra", 2))
            .unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].document.id.as_deref(), Some("doc-1"));
        assert_eq!(
            results[0].document.metadata.get("title"),
            Some(&serde_json::json!("animals"))
        );
        // "zebra" occurs three times in the matching sentence.
        assert_eq!(results[0].score, 3.0);
    }

    /// An absurd window must clamp to the document instead of overflowing
    /// `sentence_index + 1 + window` or slicing out of bounds.
    #[test]
    fn huge_window_is_clamped_without_panicking() {
        let r = SentenceWindowRetriever::from_documents(vec![Document::new("One. Two. Three.")])
            .with_window(usize::MAX);
        let docs = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(r.retrieve("Two", 1))
            .unwrap();

        assert_eq!(docs.len(), 1);
        assert!(docs[0].content.contains("One"));
        assert!(docs[0].content.contains("Three"));
    }
}
