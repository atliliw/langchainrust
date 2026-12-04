//! Namespace and pagination support for document-only backends (RAG-02).
//!
//! `VectorStore` carries vector + document data; SQLite, Redis, and MongoDB in
//! this crate are document/chunk stores and therefore cannot implement that
//! trait (there is no embedding column). [`NamespacedDocumentStore`] gives those
//! backends the same multi-tenant and cursor-pagination capabilities without
//! forcing a fake vector API:
//!
//! - namespaces are a natural key prefix on every backend (SQLite rows, Redis
//!   keys, MongoDB documents);
//! - [`scan_after`](NamespacedDocumentStore::scan_after) has a default
//!   implementation over [`get_all_documents_with_keys`](NamespacedDocumentStore::get_all_documents_with_keys),
//!   so a backend only supplies deterministic enumeration; cursors are
//!   versioned and carry the storage key, so pagination stays correct across
//!   tenants and across deletions between pages;
//! - SQLite additionally exposes a native `begin_batch()` returning a
//!   [`DocumentStoreBatch`](crate::DocumentStoreBatch) backed by one SQLite transaction (see
//!   `sqlite_store::SQLiteDocumentStore::begin_batch`).

use async_trait::async_trait;

use crate::{Document, VectorStoreError};

/// Version marker on every cursor emitted by
/// [`NamespacedDocumentStore::scan_after`].
///
/// The marker starts with U+001F, a character that can never begin a storage
/// key: namespaces are validated to exclude it and document ids may not
/// contain it, so a versioned cursor can never be mistaken for a legacy
/// raw-key cursor (nor vice versa).
const CURSOR_VERSION_PREFIX: &str = "\u{1f}lc1:";

/// Wraps a storage key in the versioned, opaque cursor format.
fn encode_cursor(storage_key: &str) -> String {
    format!("{CURSOR_VERSION_PREFIX}{storage_key}")
}

/// Returns the storage key carried by a versioned cursor, or `None` for a
/// legacy (pre-versioning) cursor.
fn decode_cursor(cursor: &str) -> Option<&str> {
    cursor.strip_prefix(CURSOR_VERSION_PREFIX)
}

/// Multi-tenant / cursor-pagination interface for document-only backends.
#[async_trait]
pub trait NamespacedDocumentStore: Send + Sync {
    /// Adds documents inside a namespace (upsert semantics per backend).
    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError>;

    /// Gets a document by id inside a namespace.
    async fn get_document_in_namespace(
        &self,
        id: &str,
        namespace: &str,
    ) -> Result<Option<Document>, VectorStoreError>;

    /// Deletes a document by id inside a namespace.
    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError>;

    /// Returns every document in the store, in deterministic id order.
    async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError>;

    /// Returns every document paired with a **stable, unique storage key**.
    ///
    /// The key must distinguish two namespaces that contain the same logical
    /// document id (e.g. the raw SQLite/Redis key or Mongo `_id`). The default
    /// falls back to the logical id, which is only safe for backends without
    /// namespaces; namespaced backends override it.
    async fn get_all_documents_with_keys(
        &self,
    ) -> Result<Vec<(String, Document)>, VectorStoreError> {
        Ok(self
            .get_all_documents()
            .await?
            .into_iter()
            .map(|document| {
                let key = document.id.clone().unwrap_or_default();
                (key, document)
            })
            .collect())
    }

    /// Cursor-based pagination over [`get_all_documents_with_keys`](Self::get_all_documents_with_keys).
    ///
    /// The cursor is opaque; `None` starts from the beginning and a `None`
    /// result marks the end of the scan. Cursors are **versioned and carry the
    /// storage key** of the last returned document (not the logical id), so two
    /// tenants that share a document id stay distinct and a cursor keeps
    /// working when the record it points at is deleted between pages (the scan
    /// resumes at the first key after it).
    ///
    /// Legacy cursors from before cursor versioning are accepted only when
    /// their **origin is provable**. Two historical producers emitted
    /// unversioned cursors: one wrote the raw storage key, an older one wrote
    /// the logical document id. A logical id can never contain the namespace
    /// separator (U+001F), so a cursor containing it can only be a raw storage
    /// key; it resumes only if that exact key still exists. Any other
    /// unversioned cursor cannot be attributed to either producer — the
    /// current record set cannot reveal whether namespaced records existed
    /// when the cursor was issued (they may all have been deleted since) — so
    /// the call returns [`VectorStoreError::InvalidCursor`] and the scan must
    /// restart with `cursor=None`.
    async fn scan_after(
        &self,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<(Vec<Document>, Option<String>), VectorStoreError> {
        if limit == 0 {
            return Ok((Vec::new(), None));
        }
        let mut documents = self.get_all_documents_with_keys().await?;
        documents.sort_by(|(left_key, left), (right_key, right)| {
            left_key.cmp(right_key).then_with(|| left.id.cmp(&right.id))
        });
        let start = match cursor {
            None => 0,
            Some(cursor) => match decode_cursor(cursor) {
                // Resume at the first key strictly greater than the cursor's.
                // This is a positional lookup on the key alone, so deleting
                // the cursor record does not move the resume point.
                Some(key) => documents.partition_point(|(stored, _)| stored.as_str() <= key),
                None => {
                    // Unversioned cursor: the raw-key producer and the older
                    // logical-id producer cannot be told apart from the string,
                    // nor from the current records (every namespaced record may
                    // since have been deleted). Only a separator-bearing cursor
                    // has a provable origin, because ids may not contain U+001F.
                    if !cursor.contains(crate::NAMESPACE_SEPARATOR) {
                        return Err(VectorStoreError::InvalidCursor(format!(
                            "cursor {cursor:?} is unversioned and its origin cannot be \
                             verified (raw storage key vs. logical id of a possibly deleted \
                             namespaced record); resuming could repeat or skip records — \
                             restart the scan with cursor=None"
                        )));
                    }
                    let index = documents.partition_point(|(stored, _)| stored.as_str() < cursor);
                    if documents
                        .get(index)
                        .is_some_and(|(stored, _)| stored.as_str() == cursor)
                    {
                        index + 1
                    } else {
                        return Err(VectorStoreError::InvalidCursor(format!(
                            "cursor {cursor:?} does not name an existing storage key; \
                             resuming could skip records — restart the scan with cursor=None"
                        )));
                    }
                }
            },
        };
        let total = documents.len();
        let end = start.saturating_add(limit).min(total);
        let next = if end < total {
            documents
                .get(end.saturating_sub(1))
                .map(|(key, _)| encode_cursor(key))
        } else {
            None
        };
        let page: Vec<Document> = documents
            .drain(start..end)
            .map(|(_, document)| document)
            .collect();
        Ok((page, next))
    }
}

#[cfg(test)]
mod pagination_tests {
    use super::*;
    use async_trait::async_trait;

    struct FakeStore {
        records: Vec<(String, Document)>,
    }

    #[async_trait]
    impl NamespacedDocumentStore for FakeStore {
        async fn add_documents_in_namespace(
            &self,
            _documents: Vec<Document>,
            _namespace: &str,
        ) -> Result<Vec<String>, VectorStoreError> {
            unreachable!()
        }

        async fn get_document_in_namespace(
            &self,
            _id: &str,
            _namespace: &str,
        ) -> Result<Option<Document>, VectorStoreError> {
            unreachable!()
        }

        async fn delete_in_namespace(
            &self,
            _id: &str,
            _namespace: &str,
        ) -> Result<(), VectorStoreError> {
            unreachable!()
        }

        async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
            Ok(self
                .records
                .iter()
                .map(|(_, document)| document.clone())
                .collect())
        }

        async fn get_all_documents_with_keys(
            &self,
        ) -> Result<Vec<(String, Document)>, VectorStoreError> {
            Ok(self.records.clone())
        }
    }

    #[tokio::test]
    async fn scan_after_does_not_repeat_duplicate_logical_ids() {
        let same = Document::new("same content").with_id("same");
        let other = Document::new("other").with_id("other");
        let store = FakeStore {
            records: vec![
                (
                    format!("tenant-a{}same", crate::NAMESPACE_SEPARATOR),
                    same.clone(),
                ),
                (format!("tenant-b{}same", crate::NAMESPACE_SEPARATOR), same),
                ("other".to_string(), other),
            ],
        };

        let mut seen = 0usize;
        let mut cursor: Option<String> = None;
        loop {
            let (page, next) = store.scan_after(cursor.as_deref(), 1).await.unwrap();
            seen += page.len();
            assert!(seen <= 3, "pagination revisited a page");
            match next {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        assert_eq!(seen, 3, "every record must be visited exactly once");
    }
}

#[cfg(test)]
mod cursor_deletion_tests {
    use super::*;
    use async_trait::async_trait;
    use std::sync::Mutex;

    struct MutableStore {
        records: Mutex<Vec<(String, Document)>>,
    }

    #[async_trait]
    impl NamespacedDocumentStore for MutableStore {
        async fn add_documents_in_namespace(
            &self,
            _documents: Vec<Document>,
            _namespace: &str,
        ) -> Result<Vec<String>, VectorStoreError> {
            unreachable!()
        }

        async fn get_document_in_namespace(
            &self,
            _id: &str,
            _namespace: &str,
        ) -> Result<Option<Document>, VectorStoreError> {
            unreachable!()
        }

        async fn delete_in_namespace(
            &self,
            _id: &str,
            _namespace: &str,
        ) -> Result<(), VectorStoreError> {
            unreachable!()
        }

        async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
            Ok(self
                .records
                .lock()
                .unwrap()
                .iter()
                .map(|(_, document)| document.clone())
                .collect())
        }

        async fn get_all_documents_with_keys(
            &self,
        ) -> Result<Vec<(String, Document)>, VectorStoreError> {
            Ok(self.records.lock().unwrap().clone())
        }
    }

    #[tokio::test]
    async fn deleting_the_cursor_record_does_not_skip_the_rest() {
        let store = MutableStore {
            records: Mutex::new(vec![
                ("a".to_string(), Document::new("a").with_id("a")),
                ("b".to_string(), Document::new("b").with_id("b")),
                ("c".to_string(), Document::new("c").with_id("c")),
            ]),
        };

        let (page, next) = store.scan_after(None, 1).await.unwrap();
        assert_eq!(page[0].id.as_deref(), Some("a"));
        let cursor = next.expect("more pages");

        // The cursor is opaque but must carry the last returned record's key
        // (not its logical id) so a delete cannot move the resume point.
        let key = decode_cursor(&cursor).expect("versioned cursor");
        assert_eq!(key, "a");

        // The record the cursor points at is deleted between pages.
        store
            .records
            .lock()
            .unwrap()
            .retain(|(stored, _)| stored != key);

        let (page, next) = store.scan_after(Some(&cursor), 1).await.unwrap();
        assert_eq!(page[0].id.as_deref(), Some("b"));
        let cursor = next.expect("more pages");
        let (page, next) = store.scan_after(Some(&cursor), 1).await.unwrap();
        assert_eq!(page[0].id.as_deref(), Some("c"));
        assert!(next.is_none());
    }

    /// An unversioned cursor without the namespace separator is rejected even
    /// when the store currently has no namespaced records: the cursor may have
    /// been the logical id of a tenant record that has since been deleted (and
    /// whose key still matches a default-namespace row). Current data cannot
    /// rule that out, so no position can be trusted.
    #[tokio::test]
    async fn unversioned_cursor_without_separator_is_rejected_even_without_namespaced_records() {
        let store = MutableStore {
            records: Mutex::new(vec![
                ("a".to_string(), Document::new("a").with_id("a")),
                ("b".to_string(), Document::new("b").with_id("b")),
            ]),
        };

        let err = store.scan_after(Some("a"), 1).await.unwrap_err();
        assert!(
            matches!(err, VectorStoreError::InvalidCursor(_)),
            "expected InvalidCursor, got {err:?}"
        );
    }

    /// A legacy cursor whose record was deleted must fail loudly instead of
    /// falling back to a logical-id match: another tenant may contain the
    /// same logical id, and resuming after it would skip records.
    #[tokio::test]
    async fn deleted_legacy_cursor_is_rejected_even_if_another_tenant_shares_the_id() {
        let store = MutableStore {
            records: Mutex::new(vec![
                (
                    format!("tenant-b{}a", crate::NAMESPACE_SEPARATOR),
                    Document::new("tenant-b payload").with_id("a"),
                ),
                ("b".to_string(), Document::new("b").with_id("b")),
            ]),
        };

        // `"a"` is the legacy cursor: the default-namespace record it named is
        // already gone, and the remaining record shares only the logical id.
        // The store contains namespaced records, so `"a"` cannot be told apart
        // from a namespaced record's logical id either.
        let err = store.scan_after(Some("a"), 1).await.unwrap_err();
        assert!(
            matches!(err, VectorStoreError::InvalidCursor(_)),
            "expected InvalidCursor, got {err:?}"
        );
    }

    /// The exact ambiguity the strict rule targets: the cursor string matches
    /// a default-namespace key, but it could just as well have been the
    /// logical id of a namespaced record — resuming at the default key could
    /// start at the wrong position.
    #[tokio::test]
    async fn unversioned_cursor_is_rejected_when_namespaced_records_make_it_ambiguous() {
        let store = MutableStore {
            records: Mutex::new(vec![
                ("a".to_string(), Document::new("default a").with_id("a")),
                (
                    format!("tenant-b{}a", crate::NAMESPACE_SEPARATOR),
                    Document::new("tenant-b a").with_id("a"),
                ),
                ("b".to_string(), Document::new("b").with_id("b")),
            ]),
        };

        let err = store.scan_after(Some("a"), 1).await.unwrap_err();
        assert!(
            matches!(err, VectorStoreError::InvalidCursor(_)),
            "expected InvalidCursor, got {err:?}"
        );
    }

    /// A legacy raw key that contains the namespace separator cannot be a
    /// logical id (ids may not contain U+001F), so it stays resumable on a
    /// namespaced store.
    #[tokio::test]
    async fn unversioned_storage_key_cursor_resumes_on_a_namespaced_store() {
        let namespaced_key = format!("tenant-b{}a", crate::NAMESPACE_SEPARATOR);
        let store = MutableStore {
            records: Mutex::new(vec![
                (
                    namespaced_key.clone(),
                    Document::new("tenant-b a").with_id("a"),
                ),
                ("z".to_string(), Document::new("z").with_id("z")),
            ]),
        };

        let (page, next) = store.scan_after(Some(&namespaced_key), 1).await.unwrap();
        assert_eq!(page[0].id.as_deref(), Some("z"));
        assert!(next.is_none());
    }
}
