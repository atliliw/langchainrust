//! Human feedback records for durable runs (0.36.0, opt-in).
//!
//! Feedback is stored separately from the run journal so it can be attached
//! after a run finishes without bypassing the worker lease. Records are
//! idempotent by caller-supplied id: the same normalized content returns the
//! existing record, different content is a conflict.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use lc_agents::approval::ApprovalDecision;
use lc_agents::durable::{RunEventKind, RunJournal};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Mutex;

/// Current feedback schema version.
pub const FEEDBACK_SCHEMA_VERSION: u32 = 1;

/// What a feedback record refers to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FeedbackTarget {
    /// Run-level feedback, not tied to one action.
    Run {
        /// Run id.
        run_id: String,
    },
    /// Feedback for one recorded event.
    Event {
        /// Run id.
        run_id: String,
        /// Journal sequence number.
        seq: u64,
    },
}

impl FeedbackTarget {
    /// Run id this target belongs to.
    pub fn run_id(&self) -> &str {
        match self {
            Self::Run { run_id } | Self::Event { run_id, .. } => run_id,
        }
    }
}

/// Kind of human feedback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackKind {
    /// The action or answer was accepted.
    Accept,
    /// The action or answer was rejected.
    Reject,
    /// The action was modified.
    Modify,
    /// Free-form comment.
    Comment,
}

/// One persisted feedback record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackRecord {
    /// Schema version.
    pub schema_version: u32,
    /// Caller-supplied idempotency key.
    pub feedback_id: String,
    /// Run or event this record refers to.
    pub target: FeedbackTarget,
    /// Feedback kind.
    pub kind: FeedbackKind,
    /// Payload after the caller's redaction/retention policy.
    pub raw_payload: Value,
    /// Source label; this is not authentication.
    pub source: String,
    /// Record time (Unix ms).
    pub created_at_ms: u64,
}

impl FeedbackRecord {
    /// Builds a schema-versioned feedback record.
    pub fn new(
        feedback_id: impl Into<String>,
        target: FeedbackTarget,
        kind: FeedbackKind,
        raw_payload: Value,
        source: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: FEEDBACK_SCHEMA_VERSION,
            feedback_id: feedback_id.into(),
            target,
            kind,
            raw_payload,
            source: source.into(),
            created_at_ms: now_ms(),
        }
    }
}

/// Result of an idempotent write.
#[derive(Debug, Clone, PartialEq)]
pub enum FeedbackWrite {
    /// A new record was stored.
    Inserted(FeedbackRecord),
    /// An identical record already existed.
    Existing(FeedbackRecord),
    /// The id exists with different content.
    Conflict(FeedbackRecord),
}

/// Feedback storage failure.
#[derive(Debug, thiserror::Error)]
pub enum FeedbackError {
    /// Backend failure.
    #[error("feedback store: {0}")]
    Backend(String),
    /// No record with this id.
    #[error("feedback not found: {0}")]
    NotFound(String),
    /// Event-targeted feedback needs a journal, so the reference can be checked
    /// against the run history before it is stored.
    #[error("event-targeted feedback requires a run journal for validation")]
    JournalRequired,
    /// The referenced event is not in the journal: it was never recorded, or
    /// retention pruned it.
    #[error("feedback event {run_id}#{seq} is not present in the run journal")]
    UnknownEvent {
        /// Run that should own the event.
        run_id: String,
        /// Sequence that was not found.
        seq: u64,
    },
}

/// Feedback persistence contract.
#[async_trait]
pub trait FeedbackStore: Send + Sync {
    /// Stores `record` unless its id already exists with different content.
    async fn put_if_absent(&self, record: FeedbackRecord) -> Result<FeedbackWrite, FeedbackError>;
    /// Loads one record.
    async fn get(&self, feedback_id: &str) -> Result<Option<FeedbackRecord>, FeedbackError>;
    /// Lists records for a run, oldest first.
    async fn list_for_run(&self, run_id: &str) -> Result<Vec<FeedbackRecord>, FeedbackError>;
    /// Lists every stored record, oldest first.
    async fn list_all(&self) -> Result<Vec<FeedbackRecord>, FeedbackError>;
}

/// Process-local feedback store for tests.
#[derive(Default)]
pub struct MemoryFeedbackStore {
    records: Mutex<HashMap<String, FeedbackRecord>>,
}

impl MemoryFeedbackStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl FeedbackStore for MemoryFeedbackStore {
    async fn put_if_absent(&self, record: FeedbackRecord) -> Result<FeedbackWrite, FeedbackError> {
        let mut records = self.records.lock().await;
        match records.get(&record.feedback_id) {
            Some(existing) if same_content(existing, &record) => {
                Ok(FeedbackWrite::Existing(existing.clone()))
            }
            Some(existing) => Ok(FeedbackWrite::Conflict(existing.clone())),
            None => {
                records.insert(record.feedback_id.clone(), record.clone());
                Ok(FeedbackWrite::Inserted(record))
            }
        }
    }

    async fn get(&self, feedback_id: &str) -> Result<Option<FeedbackRecord>, FeedbackError> {
        Ok(self.records.lock().await.get(feedback_id).cloned())
    }

    async fn list_for_run(&self, run_id: &str) -> Result<Vec<FeedbackRecord>, FeedbackError> {
        let mut records: Vec<FeedbackRecord> = self
            .records
            .lock()
            .await
            .values()
            .filter(|record| record.target.run_id() == run_id)
            .cloned()
            .collect();
        sort_records(&mut records);
        Ok(records)
    }

    async fn list_all(&self) -> Result<Vec<FeedbackRecord>, FeedbackError> {
        let mut records: Vec<FeedbackRecord> =
            self.records.lock().await.values().cloned().collect();
        sort_records(&mut records);
        Ok(records)
    }
}

/// One-file-per-record persistent store.
///
/// The file name is the hex-encoded feedback id, so ids cannot escape the
/// directory. A record is written to a temp file and hard-linked into place:
/// linking fails if the id already exists, making concurrent creates safe
/// without cross-process locks. This is a single-machine backend.
pub struct FileFeedbackStore {
    dir: std::path::PathBuf,
}

impl FileFeedbackStore {
    /// Opens or creates the directory.
    pub fn new(dir: impl Into<std::path::PathBuf>) -> Result<Self, FeedbackError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|error| {
            FeedbackError::Backend(format!("create {}: {error}", dir.display()))
        })?;
        Ok(Self { dir })
    }

    fn path(&self, feedback_id: &str) -> std::path::PathBuf {
        self.dir.join(format!("{}.json", encode_id(feedback_id)))
    }
}

#[async_trait]
impl FeedbackStore for FileFeedbackStore {
    async fn put_if_absent(&self, record: FeedbackRecord) -> Result<FeedbackWrite, FeedbackError> {
        let path = self.path(&record.feedback_id);
        if let Some(existing) = read_record(&path).await? {
            return Ok(if same_content(&existing, &record) {
                FeedbackWrite::Existing(existing)
            } else {
                FeedbackWrite::Conflict(existing)
            });
        }
        let tmp = self.dir.join(format!(
            ".{}.{}.tmp",
            encode_id(&record.feedback_id),
            unique_suffix()
        ));
        let bytes = serde_json::to_vec_pretty(&record)
            .map_err(|error| FeedbackError::Backend(error.to_string()))?;
        crate::fs_atomic::write_synced(&tmp, &bytes)
            .await
            .map_err(|error| FeedbackError::Backend(format!("write {}: {error}", tmp.display())))?;
        // Hard-link is a no-replace publish: a concurrent writer that won the
        // race makes this fail, then we read and compare its record.
        let published = crate::fs_atomic::publish_no_replace(&tmp, &path)
            .await
            .map_err(|error| {
                FeedbackError::Backend(format!("publish {}: {error}", path.display()))
            });
        let _ = tokio::fs::remove_file(&tmp).await;
        match published? {
            true => {
                crate::fs_atomic::sync_parent_dir(&path)
                    .await
                    .map_err(|error| {
                        FeedbackError::Backend(format!("sync {}: {error}", path.display()))
                    })?;
                Ok(FeedbackWrite::Inserted(record))
            }
            false => match read_record(&path).await? {
                Some(existing) if same_content(&existing, &record) => {
                    Ok(FeedbackWrite::Existing(existing))
                }
                Some(existing) => Ok(FeedbackWrite::Conflict(existing)),
                None => Err(FeedbackError::Backend(
                    "feedback publish failed and no record exists".to_string(),
                )),
            },
        }
    }

    async fn get(&self, feedback_id: &str) -> Result<Option<FeedbackRecord>, FeedbackError> {
        read_record(&self.path(feedback_id))
            .await
            .map_err(|error| match error {
                FeedbackError::Backend(message) => {
                    FeedbackError::Backend(format!("read feedback {feedback_id}: {message}"))
                }
                other => other,
            })
    }

    async fn list_for_run(&self, run_id: &str) -> Result<Vec<FeedbackRecord>, FeedbackError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            FeedbackError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut records = Vec::new();
        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|error| FeedbackError::Backend(error.to_string()))?
        {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            if let Some(record) = read_record(&path).await? {
                if record.target.run_id() == run_id {
                    records.push(record);
                }
            }
        }
        sort_records(&mut records);
        Ok(records)
    }

    async fn list_all(&self) -> Result<Vec<FeedbackRecord>, FeedbackError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            FeedbackError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut records = Vec::new();
        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|error| FeedbackError::Backend(error.to_string()))?
        {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            if let Some(record) = read_record(&path).await? {
                records.push(record);
            }
        }
        sort_records(&mut records);
        Ok(records)
    }
}

/// Result of importing a feedback JSONL file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FeedbackImportSummary {
    /// New records.
    pub inserted: usize,
    /// Identical records that already existed.
    pub existing: usize,
    /// Same id with different content; the stored record is unchanged.
    pub conflicts: usize,
}

/// Serializes every record as one JSON object per line.
pub async fn export_feedback_jsonl(store: &dyn FeedbackStore) -> Result<String, FeedbackError> {
    let mut output = String::new();
    for record in store.list_all().await? {
        let line = serde_json::to_string(&record)
            .map_err(|error| FeedbackError::Backend(error.to_string()))?;
        output.push_str(&line);
        output.push('\n');
    }
    Ok(output)
}

/// Imports records from JSONL without overwriting existing ids.
///
/// Target references are not re-validated against a journal: import the
/// records into the same journal/retention context that produced them.
pub async fn import_feedback_jsonl(
    store: &dyn FeedbackStore,
    jsonl: &str,
) -> Result<FeedbackImportSummary, FeedbackError> {
    let mut summary = FeedbackImportSummary::default();
    for (index, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: FeedbackRecord = serde_json::from_str(line).map_err(|error| {
            FeedbackError::Backend(format!("parse feedback line {}: {error}", index + 1))
        })?;
        match store.put_if_absent(record).await? {
            FeedbackWrite::Inserted(_) => summary.inserted += 1,
            FeedbackWrite::Existing(_) => summary.existing += 1,
            FeedbackWrite::Conflict(_) => summary.conflicts += 1,
        }
    }
    Ok(summary)
}

/// Feedback service with idempotent writes and approval-journal import.
pub struct FeedbackService {
    store: Arc<dyn FeedbackStore>,
    journal: Option<Arc<dyn RunJournal>>,
}

impl FeedbackService {
    /// Creates a service over `store`.
    pub fn new(store: Arc<dyn FeedbackStore>) -> Self {
        Self {
            store,
            journal: None,
        }
    }

    /// Attaches the run journal used to validate `FeedbackTarget::Event`
    /// references. Without it, event-targeted records fail closed.
    pub fn with_journal(mut self, journal: Arc<dyn RunJournal>) -> Self {
        self.journal = Some(journal);
        self
    }

    /// Stores a record idempotently.
    ///
    /// Event-targeted records are checked against the journal first: the
    /// service refuses a reference that was never recorded or has been pruned
    /// by retention. Callers that cannot resolve the event can store run-level
    /// feedback instead.
    pub async fn record(&self, record: FeedbackRecord) -> Result<FeedbackWrite, FeedbackError> {
        // Idempotent retries do not need the journal: an already-stored record
        // is returned as-is even if retention later pruned its event.
        if let Some(existing) = self.store.get(&record.feedback_id).await? {
            return Ok(if same_content(&existing, &record) {
                FeedbackWrite::Existing(existing)
            } else {
                FeedbackWrite::Conflict(existing)
            });
        }
        self.validate_target(&record.target).await?;
        self.store.put_if_absent(record).await
    }

    /// Lists a run's feedback.
    pub async fn for_run(&self, run_id: &str) -> Result<Vec<FeedbackRecord>, FeedbackError> {
        self.store.list_for_run(run_id).await
    }

    /// Reports whether an event-targeted record still points at a recorded
    /// event. A record can become dangling when retention prunes the journal;
    /// it is not deleted or rewritten.
    pub async fn is_dangling(&self, record: &FeedbackRecord) -> Result<bool, FeedbackError> {
        let FeedbackTarget::Event { run_id, seq } = &record.target else {
            return Ok(false);
        };
        let journal = self
            .journal
            .as_ref()
            .ok_or(FeedbackError::JournalRequired)?;
        let events = journal
            .events(run_id)
            .await
            .map_err(|error| FeedbackError::Backend(error.to_string()))?;
        Ok(!events.iter().any(|event| event.seq == *seq))
    }

    async fn validate_target(&self, target: &FeedbackTarget) -> Result<(), FeedbackError> {
        let FeedbackTarget::Event { run_id, seq } = target else {
            return Ok(());
        };
        let journal = self
            .journal
            .as_ref()
            .ok_or(FeedbackError::JournalRequired)?;
        let events = journal
            .events(run_id)
            .await
            .map_err(|error| FeedbackError::Backend(error.to_string()))?;
        if events.iter().any(|event| event.seq == *seq) {
            Ok(())
        } else {
            Err(FeedbackError::UnknownEvent {
                run_id: run_id.clone(),
                seq: *seq,
            })
        }
    }

    /// Reads `ApprovalDecided` events and stores one idempotent feedback record
    /// per decision. Old `approved`-only events map to Accept/Reject with a
    /// `legacy` marker; reason and modified arguments stay unknown.
    pub async fn import_approvals(
        &self,
        journal: Arc<dyn RunJournal>,
        run_id: &str,
    ) -> Result<Vec<FeedbackWrite>, FeedbackError> {
        let events = journal
            .events(run_id)
            .await
            .map_err(|error| FeedbackError::Backend(error.to_string()))?;
        let mut writes = Vec::new();
        for event in events {
            let RunEventKind::ApprovalDecided {
                tool_call_id,
                approved,
                decision,
            } = &event.event
            else {
                continue;
            };
            let (kind, payload) = match decision {
                Some(ApprovalDecision::Allow) => (
                    FeedbackKind::Accept,
                    serde_json::json!({"decision": "allow", "legacy": false}),
                ),
                Some(ApprovalDecision::Deny { reason }) => (
                    FeedbackKind::Reject,
                    serde_json::json!({"decision": "deny", "reason": reason, "legacy": false}),
                ),
                Some(ApprovalDecision::Modify { arguments, note }) => (
                    FeedbackKind::Modify,
                    serde_json::json!({
                        "decision": "modify",
                        "arguments": arguments,
                        "note": note,
                        "legacy": false
                    }),
                ),
                None => (
                    if *approved {
                        FeedbackKind::Accept
                    } else {
                        FeedbackKind::Reject
                    },
                    serde_json::json!({"decision": "legacy", "approved": approved, "legacy": true}),
                ),
            };
            let mut record = FeedbackRecord::new(
                format!("approval:{run_id}:{}", event.seq),
                FeedbackTarget::Event {
                    run_id: run_id.to_string(),
                    seq: event.seq,
                },
                kind,
                payload,
                "approval-journal",
            );
            record.created_at_ms = event.at_ms;
            if let Some(tool_call_id) = tool_call_id {
                if let Some(object) = record.raw_payload.as_object_mut() {
                    object.insert(
                        "tool_call_id".to_string(),
                        Value::String(tool_call_id.clone()),
                    );
                }
            }
            writes.push(self.store.put_if_absent(record).await?);
        }
        Ok(writes)
    }
}

fn same_content(left: &FeedbackRecord, right: &FeedbackRecord) -> bool {
    left.schema_version == right.schema_version
        && left.feedback_id == right.feedback_id
        && left.target == right.target
        && left.kind == right.kind
        && left.raw_payload == right.raw_payload
        && left.source == right.source
}

fn sort_records(records: &mut [FeedbackRecord]) {
    records.sort_by(|left, right| {
        left.created_at_ms
            .cmp(&right.created_at_ms)
            .then_with(|| left.feedback_id.cmp(&right.feedback_id))
    });
}

async fn read_record(path: &std::path::Path) -> Result<Option<FeedbackRecord>, FeedbackError> {
    match tokio::fs::read(path).await {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|error| FeedbackError::Backend(format!("parse {}: {error}", path.display()))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(FeedbackError::Backend(format!(
            "read {}: {error}",
            path.display()
        ))),
    }
}

fn encode_id(feedback_id: &str) -> String {
    let mut encoded = String::with_capacity(feedback_id.len() * 2);
    for byte in feedback_id.as_bytes() {
        use std::fmt::Write;
        let _ = write!(encoded, "{byte:02x}");
    }
    encoded
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn unique_suffix() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!(
        "{}-{}-{}",
        std::process::id(),
        nanos,
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::durable::{MemoryRunJournal, RunHandle};

    fn record(id: &str) -> FeedbackRecord {
        FeedbackRecord::new(
            id,
            FeedbackTarget::Run {
                run_id: "run-1".to_string(),
            },
            FeedbackKind::Comment,
            serde_json::json!({"text": "use Rust 1.85"}),
            "user",
        )
    }

    #[tokio::test]
    async fn memory_store_is_idempotent_and_rejects_conflicts() {
        let store = MemoryFeedbackStore::new();
        assert!(matches!(
            store.put_if_absent(record("f1")).await.unwrap(),
            FeedbackWrite::Inserted(_)
        ));
        assert!(matches!(
            store.put_if_absent(record("f1")).await.unwrap(),
            FeedbackWrite::Existing(_)
        ));
        let mut changed = record("f1");
        changed.raw_payload = serde_json::json!({"text": "changed"});
        assert!(matches!(
            store.put_if_absent(changed).await.unwrap(),
            FeedbackWrite::Conflict(_)
        ));
    }

    #[tokio::test]
    async fn file_store_survives_reopen_and_lists_by_run() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileFeedbackStore::new(dir.path().join("feedback")).unwrap();
        store.put_if_absent(record("f1")).await.unwrap();
        drop(store);
        let reopened = FileFeedbackStore::new(dir.path().join("feedback")).unwrap();
        assert_eq!(reopened.get("f1").await.unwrap().unwrap().feedback_id, "f1");
        assert_eq!(reopened.list_for_run("run-1").await.unwrap().len(), 1);
        assert!(reopened.list_for_run("run-2").await.unwrap().is_empty());
    }

    fn event_record(id: &str, seq: u64) -> FeedbackRecord {
        FeedbackRecord::new(
            id,
            FeedbackTarget::Event {
                run_id: "run-1".to_string(),
                seq,
            },
            FeedbackKind::Comment,
            serde_json::json!({"text": "pin Rust 1.85"}),
            "user",
        )
    }

    #[tokio::test]
    async fn event_targets_are_validated_against_the_journal() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "run-1");
        handle
            .append(RunEventKind::RunStarted {
                input: "build it".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        let service =
            FeedbackService::new(Arc::new(MemoryFeedbackStore::new())).with_journal(journal);

        assert!(matches!(
            service.record(event_record("f-live", 0)).await.unwrap(),
            FeedbackWrite::Inserted(_)
        ));
        assert!(matches!(
            service.record(event_record("f-live", 0)).await.unwrap(),
            FeedbackWrite::Existing(_)
        ));

        let error = service
            .record(event_record("f-missing", 9))
            .await
            .unwrap_err();
        assert!(
            matches!(error, FeedbackError::UnknownEvent { seq: 9, .. }),
            "{error}"
        );
        assert!(service
            .for_run("run-1")
            .await
            .unwrap()
            .iter()
            .all(|record| record.feedback_id != "f-missing"));
    }

    #[tokio::test]
    async fn event_targets_fail_closed_without_a_journal() {
        let service = FeedbackService::new(Arc::new(MemoryFeedbackStore::new()));
        let error = service.record(event_record("f1", 0)).await.unwrap_err();
        assert!(matches!(error, FeedbackError::JournalRequired), "{error}");
        assert!(service.for_run("run-1").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn dangling_event_references_are_reported_after_pruning() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "run-1");
        handle
            .append(RunEventKind::RunStarted {
                input: "build it".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::Plan {
                iteration: 0,
                actions: Vec::new(),
                output: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 0,
                tokens: None,
            })
            .await
            .unwrap();
        let service = FeedbackService::new(Arc::new(MemoryFeedbackStore::new()))
            .with_journal(Arc::clone(&journal));

        let feedback = event_record("f-pruned", 1);
        assert!(matches!(
            service.record(feedback.clone()).await.unwrap(),
            FeedbackWrite::Inserted(_)
        ));
        assert!(!service.is_dangling(&feedback).await.unwrap());

        // keep = 1 retains the terminal event and RunStarted; seq 1 is pruned.
        journal.prune("run-1", 1).await.unwrap();
        assert!(service.is_dangling(&feedback).await.unwrap());
        assert!(
            matches!(
                service.record(feedback.clone()).await.unwrap(),
                FeedbackWrite::Existing(_)
            ),
            "an idempotent retry must not fail because retention pruned the event"
        );
        assert_eq!(
            service.for_run("run-1").await.unwrap().len(),
            1,
            "feedback is not deleted when its event is pruned"
        );

        let run_level = record("f-run-level");
        assert!(!service.is_dangling(&run_level).await.unwrap());
    }

    #[tokio::test]
    async fn feedback_retry_after_restart_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        RunHandle::new(Arc::clone(&journal), "run-1")
            .append(RunEventKind::RunStarted {
                input: "build it".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();

        let record = event_record("f-restart", 0);
        let first = FeedbackService::new(Arc::new(
            FileFeedbackStore::new(dir.path().join("feedback")).unwrap(),
        ))
        .with_journal(Arc::clone(&journal));
        assert!(matches!(
            first.record(record.clone()).await.unwrap(),
            FeedbackWrite::Inserted(_)
        ));
        drop(first);

        // "Restart": a new store and service over the same directory. The retry
        // is answered from storage, without needing the journal again.
        let restarted = FeedbackService::new(Arc::new(
            FileFeedbackStore::new(dir.path().join("feedback")).unwrap(),
        ));
        assert!(matches!(
            restarted.record(record).await.unwrap(),
            FeedbackWrite::Existing(_)
        ));
        assert_eq!(restarted.for_run("run-1").await.unwrap().len(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_file_creates_keep_exactly_one_record() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FileFeedbackStore::new(dir.path().join("feedback")).unwrap());
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let store = Arc::clone(&store);
            let record = record("f-concurrent");
            tasks.push(tokio::spawn(async move {
                store.put_if_absent(record).await.unwrap()
            }));
        }

        let mut inserted = 0;
        let mut existing = 0;
        for task in tasks {
            match task.await.unwrap() {
                FeedbackWrite::Inserted(_) => inserted += 1,
                FeedbackWrite::Existing(_) => existing += 1,
                FeedbackWrite::Conflict(_) => panic!("identical records must not conflict"),
            }
        }
        assert_eq!(inserted, 1, "the hard-link publish admits one winner");
        assert_eq!(existing, 7);
        assert_eq!(store.list_for_run("run-1").await.unwrap().len(), 1);
    }

    const CHILD_DIR: &str = "LC_FEEDBACK_CHILD_DIR";

    /// Child body of `cross_process_creates_keep_exactly_one_record`.
    #[tokio::test]
    async fn cross_process_child_writes_feedback() {
        let Some(dir) = std::env::var_os(CHILD_DIR) else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let store = FileFeedbackStore::new(dir.join("feedback")).unwrap();
        let inserted = matches!(
            store.put_if_absent(record("f-cross")).await.unwrap(),
            FeedbackWrite::Inserted(_)
        );
        if inserted {
            std::fs::write(
                dir.join(format!("winner-{}", std::process::id())),
                b"inserted",
            )
            .unwrap();
        }
    }

    #[tokio::test]
    async fn cross_process_creates_keep_exactly_one_record() {
        let dir = tempfile::tempdir().unwrap();
        let mut children = Vec::new();
        for _ in 0..8 {
            children.push(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "feedback::tests::cross_process_child_writes_feedback",
                        "--nocapture",
                    ])
                    .env(CHILD_DIR, dir.path())
                    .spawn()
                    .unwrap(),
            );
        }
        for mut child in children {
            assert!(
                child.wait().unwrap().success(),
                "a child process failed to write feedback"
            );
        }

        let winners = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with("winner-"))
            .count();
        assert_eq!(winners, 1, "exactly one process must publish the record");
        let store = FileFeedbackStore::new(dir.path().join("feedback")).unwrap();
        assert_eq!(store.list_for_run("run-1").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn approval_decisions_become_distinct_feedback() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "run-1");
        for event in [
            RunEventKind::ApprovalDecided {
                tool_call_id: Some("call-1".to_string()),
                approved: true,
                decision: Some(ApprovalDecision::Allow),
            },
            RunEventKind::ApprovalDecided {
                tool_call_id: Some("call-2".to_string()),
                approved: false,
                decision: Some(ApprovalDecision::Deny {
                    reason: "not allowed".to_string(),
                }),
            },
            RunEventKind::ApprovalDecided {
                tool_call_id: Some("call-3".to_string()),
                approved: true,
                decision: Some(ApprovalDecision::Modify {
                    arguments: serde_json::json!({"toolchain": "1.85"}),
                    note: "pin MSRV".to_string(),
                }),
            },
            RunEventKind::ApprovalDecided {
                tool_call_id: Some("call-4".to_string()),
                approved: false,
                decision: None,
            },
        ] {
            handle.append(event).await.unwrap();
        }

        let service = FeedbackService::new(Arc::new(MemoryFeedbackStore::new()));
        let writes = service
            .import_approvals(Arc::clone(&journal), "run-1")
            .await
            .unwrap();
        assert_eq!(writes.len(), 4);
        let records = service.for_run("run-1").await.unwrap();
        assert_eq!(records[0].kind, FeedbackKind::Accept);
        assert_eq!(records[1].kind, FeedbackKind::Reject);
        assert_eq!(records[2].kind, FeedbackKind::Modify);
        assert_eq!(records[3].kind, FeedbackKind::Reject);
        assert_eq!(records[3].raw_payload["legacy"], true);
        // Importing again is idempotent.
        let again = service
            .import_approvals(Arc::clone(&journal), "run-1")
            .await
            .unwrap();
        assert!(again
            .iter()
            .all(|write| matches!(write, FeedbackWrite::Existing(_))));
    }

    #[tokio::test]
    async fn export_import_round_trip_is_idempotent_and_reports_conflicts() {
        let source = MemoryFeedbackStore::new();
        let record = FeedbackRecord::new(
            "fb-1",
            FeedbackTarget::Run {
                run_id: "run-1".to_string(),
            },
            FeedbackKind::Comment,
            serde_json::json!({"text": "pin 1.85"}),
            "test",
        );
        source.put_if_absent(record).await.unwrap();
        let jsonl = export_feedback_jsonl(&source).await.unwrap();
        assert_eq!(jsonl.lines().count(), 1);

        let dir = tempfile::tempdir().unwrap();
        let target = FileFeedbackStore::new(dir.path()).unwrap();
        let summary = import_feedback_jsonl(&target, &jsonl).await.unwrap();
        assert_eq!(summary.inserted, 1);
        let summary = import_feedback_jsonl(&target, &jsonl).await.unwrap();
        assert_eq!(summary.existing, 1);

        let mut value: serde_json::Value = serde_json::from_str(jsonl.trim()).unwrap();
        value["raw_payload"]["text"] = serde_json::json!("different");
        let changed = serde_json::to_string(&value).unwrap();
        let summary = import_feedback_jsonl(&target, &changed).await.unwrap();
        assert_eq!(summary.conflicts, 1);
        let stored = target.get("fb-1").await.unwrap().unwrap();
        assert_eq!(stored.raw_payload["text"], "pin 1.85");
    }
}
