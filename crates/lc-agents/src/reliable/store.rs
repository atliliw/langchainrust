use super::{now_ms, OperationRecord, OperationStoreError, ToolOperationState, ToolOperationStore};
use async_trait::async_trait;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Process-local store for tests and the first iteration.
///
/// Claims carry a lease; an expired owner can be taken over. Nothing here is
/// durable across a process crash.
#[derive(Debug)]
pub struct MemoryToolOperationStore {
    records: Mutex<HashMap<String, OperationRecord>>,
    claim_ttl: Duration,
}

impl Default for MemoryToolOperationStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryToolOperationStore {
    /// Creates an empty store with a 60-second claim lease.
    pub fn new() -> Self {
        Self {
            records: Mutex::new(HashMap::new()),
            claim_ttl: Duration::from_secs(60),
        }
    }

    /// Overrides the claim lease.
    pub fn with_claim_ttl(mut self, claim_ttl: Duration) -> Self {
        self.claim_ttl = claim_ttl;
        self
    }

    fn records(&self) -> std::sync::MutexGuard<'_, HashMap<String, OperationRecord>> {
        self.records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[async_trait]
impl ToolOperationStore for MemoryToolOperationStore {
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<OperationRecord>, OperationStoreError> {
        Ok(self.records().get(operation_id).cloned())
    }

    async fn create(&self, record: OperationRecord) -> Result<bool, OperationStoreError> {
        let mut records = self.records();
        if records.contains_key(&record.operation_id) {
            return Ok(false);
        }
        records.insert(record.operation_id.clone(), record);
        Ok(true)
    }

    async fn compare_and_swap(
        &self,
        expected_version: u64,
        mut next: OperationRecord,
    ) -> Result<bool, OperationStoreError> {
        let mut records = self.records();
        let current = records
            .get(&next.operation_id)
            .ok_or_else(|| OperationStoreError::NotFound(next.operation_id.clone()))?;
        if current.version != expected_version {
            return Ok(false);
        }
        // Fencing: a worker whose claim expired and was taken over must not
        // overwrite the new owner's state.
        if current.owner != next.owner {
            return Ok(false);
        }
        next.version = expected_version.saturating_add(1);
        next.updated_at_ms = now_ms();
        records.insert(next.operation_id.clone(), next);
        Ok(true)
    }

    async fn claim(&self, operation_id: &str, owner: &str) -> Result<bool, OperationStoreError> {
        let mut records = self.records();
        let record = records
            .get_mut(operation_id)
            .ok_or_else(|| OperationStoreError::NotFound(operation_id.to_string()))?;
        let now = now_ms();
        let live_other_owner = record
            .owner
            .as_deref()
            .is_some_and(|current| current != owner)
            && record
                .owner_expires_at_ms
                .is_some_and(|expires| expires > now);
        if live_other_owner {
            return Ok(false);
        }
        record.owner = Some(owner.to_string());
        record.owner_expires_at_ms = Some(now.saturating_add(self.claim_ttl.as_millis() as u64));
        Ok(true)
    }

    fn claim_ttl(&self) -> Duration {
        self.claim_ttl
    }

    async fn release(&self, operation_id: &str, owner: &str) -> Result<(), OperationStoreError> {
        let mut records = self.records();
        let Some(record) = records.get_mut(operation_id) else {
            return Ok(());
        };
        if record.owner.as_deref() == Some(owner) {
            record.owner = None;
            record.owner_expires_at_ms = None;
        }
        Ok(())
    }

    async fn unfinished_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        Ok(self
            .records()
            .values()
            .filter(|record| {
                record.run_id == run_id
                    && matches!(
                        record.state,
                        ToolOperationState::Prepared
                            | ToolOperationState::InFlight
                            | ToolOperationState::Unknown
                            | ToolOperationState::NeedsReview
                    )
            })
            .cloned()
            .collect())
    }

    async fn operations_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        Ok(self
            .records()
            .values()
            .filter(|record| record.run_id == run_id)
            .cloned()
            .collect())
    }
}

/// One JSON file per operation, with atomic temp-file replacement and a
/// cross-process advisory lock for the read-modify-write window.
///
/// This is the single-machine durable backend. It still cannot prove what an
/// external service did; tools must implement query/idempotency for that.
#[derive(Debug)]
pub struct FileToolOperationStore {
    dir: PathBuf,
    claim_ttl: Duration,
}

impl FileToolOperationStore {
    /// Creates the directory if needed.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, OperationStoreError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|error| {
            OperationStoreError::Backend(format!("create {}: {error}", dir.display()))
        })?;
        Ok(Self {
            dir,
            claim_ttl: Duration::from_secs(60),
        })
    }

    /// Overrides the claim lease.
    pub fn with_claim_ttl(mut self, claim_ttl: Duration) -> Self {
        self.claim_ttl = claim_ttl;
        self
    }

    fn path(&self, operation_id: &str) -> Result<PathBuf, OperationStoreError> {
        if operation_id.is_empty()
            || !operation_id.chars().all(|character| {
                character.is_ascii_alphanumeric() || character == '-' || character == '_'
            })
        {
            return Err(OperationStoreError::Backend(format!(
                "invalid operation id for a file store: {operation_id:?}"
            )));
        }
        Ok(self.dir.join(format!("{operation_id}.json")))
    }

    async fn lock(&self) -> Result<std::fs::File, OperationStoreError> {
        let path = self.dir.join(".lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|error| {
                OperationStoreError::Backend(format!("open lock {}: {error}", path.display()))
            })?;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match fs4::FileExt::try_lock(&file) {
                Ok(()) => return Ok(file),
                Err(fs4::TryLockError::WouldBlock) => {
                    if Instant::now() >= deadline {
                        return Err(OperationStoreError::Backend(format!(
                            "timed out waiting for operation-store lock {}",
                            path.display()
                        )));
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Err(fs4::TryLockError::Error(error)) => {
                    return Err(OperationStoreError::Backend(format!(
                        "lock {}: {error}",
                        path.display()
                    )));
                }
            }
        }
    }

    async fn read_path(
        &self,
        path: &std::path::Path,
    ) -> Result<Option<OperationRecord>, OperationStoreError> {
        let bytes = match tokio::fs::read(path).await {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(OperationStoreError::Backend(format!(
                    "read {}: {error}",
                    path.display()
                )));
            }
        };
        serde_json::from_slice(&bytes).map(Some).map_err(|error| {
            OperationStoreError::Backend(format!("parse {}: {error}", path.display()))
        })
    }

    async fn write_record(&self, record: &OperationRecord) -> Result<(), OperationStoreError> {
        let path = self.path(&record.operation_id)?;
        let tmp = self.dir.join(format!(
            ".{}.{}.tmp",
            record.operation_id,
            uuid::Uuid::new_v4().simple()
        ));
        let bytes = serde_json::to_vec_pretty(record).map_err(|error| {
            OperationStoreError::Backend(format!("serialize operation record: {error}"))
        })?;
        tokio::fs::write(&tmp, &bytes).await.map_err(|error| {
            OperationStoreError::Backend(format!("write {}: {error}", tmp.display()))
        })?;
        // A successful return must survive power loss, not only a process kill.
        tokio::fs::OpenOptions::new()
            .write(true)
            .open(&tmp)
            .await
            .map_err(|error| {
                OperationStoreError::Backend(format!("open {}: {error}", tmp.display()))
            })?
            .sync_all()
            .await
            .map_err(|error| {
                OperationStoreError::Backend(format!("fsync {}: {error}", tmp.display()))
            })?;
        if let Err(error) = tokio::fs::rename(&tmp, &path).await {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(OperationStoreError::Backend(format!(
                "publish {}: {error}",
                path.display()
            )));
        }
        // Persist the directory entry on platforms that support it.
        #[cfg(unix)]
        {
            if let Ok(dir) = tokio::fs::File::open(&self.dir).await {
                let _ = dir.sync_all().await;
            }
        }
        Ok(())
    }
}

#[async_trait]
impl ToolOperationStore for FileToolOperationStore {
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<OperationRecord>, OperationStoreError> {
        let path = self.path(operation_id)?;
        let _lock = self.lock().await?;
        self.read_path(&path).await
    }

    async fn create(&self, record: OperationRecord) -> Result<bool, OperationStoreError> {
        let path = self.path(&record.operation_id)?;
        let _lock = self.lock().await?;
        if path.exists() {
            return Ok(false);
        }
        self.write_record(&record).await?;
        Ok(true)
    }

    async fn compare_and_swap(
        &self,
        expected_version: u64,
        mut next: OperationRecord,
    ) -> Result<bool, OperationStoreError> {
        let path = self.path(&next.operation_id)?;
        let _lock = self.lock().await?;
        let Some(current) = self.read_path(&path).await? else {
            return Err(OperationStoreError::NotFound(next.operation_id.clone()));
        };
        if current.version != expected_version || current.owner != next.owner {
            return Ok(false);
        }
        next.version = expected_version.saturating_add(1);
        next.updated_at_ms = now_ms();
        self.write_record(&next).await?;
        Ok(true)
    }

    async fn claim(&self, operation_id: &str, owner: &str) -> Result<bool, OperationStoreError> {
        let path = self.path(operation_id)?;
        let _lock = self.lock().await?;
        let Some(mut record) = self.read_path(&path).await? else {
            return Err(OperationStoreError::NotFound(operation_id.to_string()));
        };
        let now = now_ms();
        let live_other_owner = record
            .owner
            .as_deref()
            .is_some_and(|current| current != owner)
            && record
                .owner_expires_at_ms
                .is_some_and(|expires| expires > now);
        if live_other_owner {
            return Ok(false);
        }
        record.owner = Some(owner.to_string());
        record.owner_expires_at_ms = Some(now.saturating_add(self.claim_ttl.as_millis() as u64));
        record.updated_at_ms = now;
        self.write_record(&record).await?;
        Ok(true)
    }

    fn claim_ttl(&self) -> Duration {
        self.claim_ttl
    }

    async fn release(&self, operation_id: &str, owner: &str) -> Result<(), OperationStoreError> {
        let path = self.path(operation_id)?;
        let _lock = self.lock().await?;
        let Some(mut record) = self.read_path(&path).await? else {
            return Ok(());
        };
        if record.owner.as_deref() == Some(owner) {
            record.owner = None;
            record.owner_expires_at_ms = None;
            record.updated_at_ms = now_ms();
            self.write_record(&record).await?;
        }
        Ok(())
    }

    async fn unfinished_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        let _lock = self.lock().await?;
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            OperationStoreError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut records = Vec::new();
        while let Some(entry) = entries.next_entry().await.map_err(|error| {
            OperationStoreError::Backend(format!("read {}: {error}", self.dir.display()))
        })? {
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
                continue;
            }
            if let Some(record) = self.read_path(&path).await? {
                if record.run_id == run_id
                    && matches!(
                        record.state,
                        ToolOperationState::Prepared
                            | ToolOperationState::InFlight
                            | ToolOperationState::Unknown
                            | ToolOperationState::NeedsReview
                    )
                {
                    records.push(record);
                }
            }
        }
        Ok(records)
    }

    async fn operations_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        let _lock = self.lock().await?;
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            OperationStoreError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut records = Vec::new();
        while let Some(entry) = entries.next_entry().await.map_err(|error| {
            OperationStoreError::Backend(format!("read {}: {error}", self.dir.display()))
        })? {
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
                continue;
            }
            if let Some(record) = self.read_path(&path).await? {
                if record.run_id == run_id {
                    records.push(record);
                }
            }
        }
        Ok(records)
    }
}
