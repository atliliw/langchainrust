//! Business verification and evidence reports (0.37.0 F05).
//!
//! Execution status, tool result and business checks are reported separately.
//! A tool that returned an error or a check that targeted an old resource version
//! can never be summarized as "verified"; verifier exceptions and missing
//! evidence stay `Unverifiable` so they can be retried independently.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sha2::Digest;
use tokio::sync::Mutex;

/// Result of one business check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    /// The check passed.
    Passed,
    /// The check ran and the business assertion failed.
    Failed,
    /// Evidence was missing/expired, the verifier threw, or the target version
    /// did not match, so the check could not be trusted.
    Unverifiable,
    /// The check was skipped because of policy, budget or a precondition.
    NotExecuted,
}

/// Execution/tool layer state reported alongside business checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionState {
    /// Execution completed and the tool result is confirmed.
    Confirmed,
    /// Execution is still running.
    Running,
    /// The outcome is unknown (crash/disconnect/cancel unconfirmed).
    Unknown,
    /// Execution or tool result failed.
    Failed,
}

/// One evidence check result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceCheck {
    /// Stable check id.
    pub check_id: String,
    /// Verifier version used.
    pub verifier_version: String,
    /// Whether this check is required for the overall conclusion.
    pub required: bool,
    /// Check outcome.
    pub status: CheckStatus,
    /// Human-readable reason for failure/unverifiable/not executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Evidence references (paths, hashes, audit ids).
    #[serde(default)]
    pub evidence_refs: Vec<String>,
    /// Resource version this check actually validated.
    pub target_version: String,
    /// Artifact digest this check actually validated, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_digest: Option<String>,
}

impl EvidenceCheck {
    /// Builds a passed check.
    pub fn passed(
        check_id: impl Into<String>,
        verifier_version: impl Into<String>,
        target_version: impl Into<String>,
    ) -> Self {
        Self {
            check_id: check_id.into(),
            verifier_version: verifier_version.into(),
            required: true,
            status: CheckStatus::Passed,
            reason: None,
            evidence_refs: Vec::new(),
            target_version: target_version.into(),
            artifact_digest: None,
        }
    }

    /// Marks the check optional.
    pub fn optional(mut self) -> Self {
        self.required = false;
        self
    }

    /// Adds an evidence reference.
    pub fn with_evidence(mut self, reference: impl Into<String>) -> Self {
        self.evidence_refs.push(reference.into());
        self
    }

    /// Sets the artifact digest validated by this check.
    pub fn with_artifact_digest(mut self, digest: impl Into<String>) -> Self {
        self.artifact_digest = Some(digest.into());
        self
    }

    /// Builds a failed check.
    pub fn failed(
        check_id: impl Into<String>,
        verifier_version: impl Into<String>,
        target_version: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            check_id: check_id.into(),
            verifier_version: verifier_version.into(),
            required: true,
            status: CheckStatus::Failed,
            reason: Some(reason.into()),
            evidence_refs: Vec::new(),
            target_version: target_version.into(),
            artifact_digest: None,
        }
    }

    /// Builds an unverifiable check (verifier error, missing evidence, etc.).
    pub fn unverifiable(
        check_id: impl Into<String>,
        verifier_version: impl Into<String>,
        target_version: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            check_id: check_id.into(),
            verifier_version: verifier_version.into(),
            required: true,
            status: CheckStatus::Unverifiable,
            reason: Some(reason.into()),
            evidence_refs: Vec::new(),
            target_version: target_version.into(),
            artifact_digest: None,
        }
    }

    /// Builds a check skipped because policy/budget/precondition blocked it.
    pub fn not_executed(
        check_id: impl Into<String>,
        verifier_version: impl Into<String>,
        target_version: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            check_id: check_id.into(),
            verifier_version: verifier_version.into(),
            required: true,
            status: CheckStatus::NotExecuted,
            reason: Some(reason.into()),
            evidence_refs: Vec::new(),
            target_version: target_version.into(),
            artifact_digest: None,
        }
    }
}

/// Overall conclusion of a delivery report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceConclusion {
    /// Target version matched, all required checks passed and evidence exists.
    Verified,
    /// Execution confirmed and a required business check failed.
    Failed,
    /// A required check could not be verified (missing evidence, verifier error,
    /// old target version).
    Unverifiable,
    /// No required checks were configured; the task is explicitly unverified.
    Unverified,
    /// Execution or tool result failed; checks were not evaluated.
    ExecutionFailed,
}

/// Complete evidence report for one task result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EvidenceReport {
    /// Run id.
    pub run_id: String,
    /// Expected target resource version.
    pub target_version: String,
    /// Expected artifact digest, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_digest: Option<String>,
    /// Execution layer state.
    pub execution_state: ExecutionState,
    /// Tool layer result text, when the tool failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_error: Option<String>,
    /// Individual check results.
    pub checks: Vec<EvidenceCheck>,
    /// Overall conclusion.
    pub conclusion: EvidenceConclusion,
}

impl<'de> Deserialize<'de> for EvidenceReport {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            run_id: String,
            target_version: String,
            #[serde(default)]
            artifact_digest: Option<String>,
            execution_state: ExecutionState,
            #[serde(default)]
            tool_error: Option<String>,
            checks: Vec<EvidenceCheck>,
        }

        let wire = Wire::deserialize(deserializer)?;
        // `conclusion` is derived from execution state and checks. Ignore any
        // serialized value so an untrusted report cannot claim `verified` with
        // failed or missing checks.
        Ok(Self::assemble(
            wire.run_id,
            wire.target_version,
            wire.artifact_digest,
            wire.execution_state,
            wire.tool_error,
            wire.checks,
        ))
    }
}

impl EvidenceReport {
    /// Builds and classifies a report from execution/tool state and checks.
    pub fn assemble(
        run_id: impl Into<String>,
        target_version: impl Into<String>,
        artifact_digest: Option<String>,
        execution_state: ExecutionState,
        tool_error: Option<String>,
        checks: Vec<EvidenceCheck>,
    ) -> Self {
        let target_version = target_version.into();
        let conclusion = classify(
            &target_version,
            artifact_digest.as_deref(),
            execution_state,
            tool_error.as_deref(),
            &checks,
        );
        Self {
            run_id: run_id.into(),
            target_version,
            artifact_digest,
            execution_state,
            tool_error,
            checks,
            conclusion,
        }
    }

    /// Recomputes the overall conclusion from the current execution state,
    /// tool error, target version/digest and checks.
    pub fn recompute_conclusion(&self) -> EvidenceConclusion {
        classify(
            &self.target_version,
            self.artifact_digest.as_deref(),
            self.execution_state,
            self.tool_error.as_deref(),
            &self.checks,
        )
    }

    /// Returns a report whose conclusion matches its evidence fields.
    pub fn reclassified(mut self) -> Self {
        self.conclusion = self.recompute_conclusion();
        self
    }

    /// Replaces checks and re-classifies, for an independent re-verification of
    /// the same immutable artifact without re-running the original operation.
    ///
    /// Checks that do not name an artifact digest inherit this report's
    /// artifact digest, because re-verification targets the same artifact.
    pub fn with_reverified_checks(&self, mut checks: Vec<EvidenceCheck>) -> Self {
        for check in &mut checks {
            if check.artifact_digest.is_none() {
                check.artifact_digest = self.artifact_digest.clone();
            }
        }
        Self::assemble(
            self.run_id.clone(),
            self.target_version.clone(),
            self.artifact_digest.clone(),
            self.execution_state,
            self.tool_error.clone(),
            checks,
        )
    }

    /// Short summary for handoff/report text. Uses the same conclusion as the
    /// structured report.
    pub fn summary_line(&self) -> String {
        format!(
            "conclusion={:?} execution={:?} target_version={} checks={}",
            self.conclusion,
            self.execution_state,
            self.target_version,
            self.checks.len()
        )
    }
}

/// Evidence report store errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EvidenceStoreError {
    /// Storage failure.
    #[error("evidence store error: {0}")]
    Store(String),
    /// Run id is not safe for use as a file name.
    #[error("invalid run id for evidence report: {0}")]
    InvalidRunId(String),
    /// The store does not implement the requested scoped operation.
    #[error("evidence store does not support scoped access: {0}")]
    Unsupported(String),
}

/// Durable storage for the latest evidence report per run.
#[async_trait]
pub trait EvidenceReportStore: Send + Sync {
    /// Saves (replaces) the report for `report.run_id`.
    async fn save(&self, report: &EvidenceReport) -> Result<(), EvidenceStoreError>;
    /// Loads the report for `run_id`.
    async fn load(&self, run_id: &str) -> Result<Option<EvidenceReport>, EvidenceStoreError>;
    /// Saves a report scoped to a tenant/owner.
    ///
    /// Stores that support multi-tenant isolation must override this method.
    /// For the empty scope (legacy single-tenant/ownerless runs), the default
    /// forwards to the unscoped [`Self::save`] so older stores keep working.
    /// Any non-empty scope fails closed instead of silently sharing the
    /// unscoped key.
    async fn save_scoped(
        &self,
        scope: &str,
        report: &EvidenceReport,
    ) -> Result<(), EvidenceStoreError> {
        if scope.is_empty() {
            return self.save(report).await;
        }
        Err(EvidenceStoreError::Unsupported(
            "store must implement save_scoped for non-empty scoped evidence writes; unscoped stores only support the legacy empty scope".to_string(),
        ))
    }
    /// Loads a report scoped to a tenant/owner.
    ///
    /// Stores that support multi-tenant isolation must override this method.
    /// For the empty scope (legacy single-tenant/ownerless runs), the default
    /// forwards to the unscoped [`Self::load`]; a non-empty scope fails closed.
    async fn load_scoped(
        &self,
        scope: &str,
        run_id: &str,
    ) -> Result<Option<EvidenceReport>, EvidenceStoreError> {
        if scope.is_empty() {
            return self.load(run_id).await;
        }
        Err(EvidenceStoreError::Unsupported(
            "store must implement load_scoped for non-empty scoped evidence reads; unscoped stores only support the legacy empty scope".to_string(),
        ))
    }
}

/// Process-local evidence report store.
#[derive(Debug, Default)]
pub struct MemoryEvidenceReportStore {
    reports: Mutex<BTreeMap<(String, String), EvidenceReport>>,
}

impl MemoryEvidenceReportStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl EvidenceReportStore for MemoryEvidenceReportStore {
    async fn save(&self, report: &EvidenceReport) -> Result<(), EvidenceStoreError> {
        self.save_scoped("", report).await
    }

    async fn load(&self, run_id: &str) -> Result<Option<EvidenceReport>, EvidenceStoreError> {
        self.load_scoped("", run_id).await
    }

    async fn save_scoped(
        &self,
        scope: &str,
        report: &EvidenceReport,
    ) -> Result<(), EvidenceStoreError> {
        let report = report.clone().reclassified();
        self.reports
            .lock()
            .await
            .insert((scope.to_string(), report.run_id.clone()), report);
        Ok(())
    }

    async fn load_scoped(
        &self,
        scope: &str,
        run_id: &str,
    ) -> Result<Option<EvidenceReport>, EvidenceStoreError> {
        Ok(self
            .reports
            .lock()
            .await
            .get(&(scope.to_string(), run_id.to_string()))
            .cloned())
    }
}

/// Envelope persisted for scoped report files so a hand-placed or mismatched
/// file cannot be read under the wrong tenant/owner scope. Legacy unscoped
/// files keep the raw [`EvidenceReport`] JSON shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ScopedEvidenceFile {
    scope: String,
    report: EvidenceReport,
}

/// File-backed evidence report store (one JSON file per run).
#[derive(Debug, Clone)]
pub struct FileEvidenceReportStore {
    dir: PathBuf,
    lock: Arc<Mutex<()>>,
}

impl FileEvidenceReportStore {
    /// Opens or creates a store under `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, EvidenceStoreError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|error| EvidenceStoreError::Store(format!("{}: {error}", dir.display())))?;
        Ok(Self {
            dir,
            lock: Arc::new(Mutex::new(())),
        })
    }

    /// Directory that holds report files.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path_for_scoped(&self, scope: &str, run_id: &str) -> Result<PathBuf, EvidenceStoreError> {
        if run_id.is_empty()
            || !run_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
            || run_id.contains("..")
        {
            return Err(EvidenceStoreError::InvalidRunId(run_id.to_string()));
        }
        if scope.is_empty() {
            Ok(self.dir.join(format!("{run_id}.json")))
        } else {
            // SHA-256 of the full scope; avoids FNV-64 collisions and keeps
            // arbitrary tenant/owner ids out of the file name.
            let digest = sha2::Sha256::digest(scope.as_bytes());
            use std::fmt::Write as _;
            let mut hex = String::with_capacity(64);
            for byte in digest {
                let _ = write!(hex, "{byte:02x}");
            }
            Ok(self.dir.join(format!("{hex}-{run_id}.json")))
        }
    }
}

#[async_trait]
impl EvidenceReportStore for FileEvidenceReportStore {
    async fn save(&self, report: &EvidenceReport) -> Result<(), EvidenceStoreError> {
        self.save_scoped("", report).await
    }

    async fn load(&self, run_id: &str) -> Result<Option<EvidenceReport>, EvidenceStoreError> {
        self.load_scoped("", run_id).await
    }

    async fn save_scoped(
        &self,
        scope: &str,
        report: &EvidenceReport,
    ) -> Result<(), EvidenceStoreError> {
        let _guard = self.lock.lock().await;
        let report = report.clone().reclassified();
        let run_id = report.run_id.clone();
        let path = self.path_for_scoped(scope, &run_id)?;
        let json = if scope.is_empty() {
            serde_json::to_vec_pretty(&report)
                .map_err(|error| EvidenceStoreError::Store(error.to_string()))?
        } else {
            serde_json::to_vec_pretty(&ScopedEvidenceFile {
                scope: scope.to_string(),
                report,
            })
            .map_err(|error| EvidenceStoreError::Store(error.to_string()))?
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let temp = self
            .dir
            .join(format!(".{}.{}.{}.tmp", std::process::id(), run_id, stamp));
        std::fs::write(&temp, json)
            .map_err(|error| EvidenceStoreError::Store(format!("{}: {error}", temp.display())))?;
        std::fs::rename(&temp, &path)
            .map_err(|error| EvidenceStoreError::Store(format!("{}: {error}", path.display())))?;
        Ok(())
    }

    async fn load_scoped(
        &self,
        scope: &str,
        run_id: &str,
    ) -> Result<Option<EvidenceReport>, EvidenceStoreError> {
        let _guard = self.lock.lock().await;
        let path = self.path_for_scoped(scope, run_id)?;
        match std::fs::read(&path) {
            Ok(bytes) => {
                if scope.is_empty() {
                    // Legacy unscoped files are the raw report JSON.
                    serde_json::from_slice::<EvidenceReport>(&bytes)
                        .map(Some)
                        .map_err(|error| EvidenceStoreError::Store(error.to_string()))
                } else {
                    let file: ScopedEvidenceFile = serde_json::from_slice(&bytes)
                        .map_err(|error| EvidenceStoreError::Store(error.to_string()))?;
                    if file.scope != scope {
                        return Err(EvidenceStoreError::Store(format!(
                            "evidence report scope mismatch for '{}': file scope does not match the requested scope",
                            path.display()
                        )));
                    }
                    Ok(Some(file.report))
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(EvidenceStoreError::Store(format!(
                "{}: {error}",
                path.display()
            ))),
        }
    }
}

fn classify(
    target_version: &str,
    artifact_digest: Option<&str>,
    execution_state: ExecutionState,
    tool_error: Option<&str>,
    checks: &[EvidenceCheck],
) -> EvidenceConclusion {
    if execution_state == ExecutionState::Failed || tool_error.is_some() {
        return EvidenceConclusion::ExecutionFailed;
    }
    if execution_state != ExecutionState::Confirmed {
        return EvidenceConclusion::Unverifiable;
    }
    if checks.is_empty() {
        return EvidenceConclusion::Unverified;
    }
    let mut failed = false;
    let mut unverifiable = false;
    let mut executed_any = false;
    for check in checks {
        let version_matches = check.target_version == target_version;
        let digest_matches = match (artifact_digest, check.artifact_digest.as_deref()) {
            (Some(expected), Some(actual)) => expected == actual,
            (Some(_), None) => false,
            (None, _) => true,
        };
        if check.status != CheckStatus::NotExecuted && (!version_matches || !digest_matches) {
            // A check for another version/digest never verifies this target.
            if check.required {
                unverifiable = true;
            }
            continue;
        }
        match check.status {
            CheckStatus::Passed => executed_any = true,
            CheckStatus::Failed => {
                if check.required {
                    failed = true;
                }
            }
            CheckStatus::Unverifiable => {
                if check.required {
                    unverifiable = true;
                }
            }
            CheckStatus::NotExecuted => {
                if check.required {
                    unverifiable = true;
                }
            }
        }
    }
    if failed {
        EvidenceConclusion::Failed
    } else if unverifiable {
        EvidenceConclusion::Unverifiable
    } else if !executed_any {
        EvidenceConclusion::Unverified
    } else if checks
        .iter()
        .any(|check| check.required && check.status == CheckStatus::Passed)
    {
        EvidenceConclusion::Verified
    } else {
        EvidenceConclusion::Unverified
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_error_reports_execution_failure_not_verified() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            Some("digest-2".to_string()),
            ExecutionState::Confirmed,
            Some("remote tool returned isError".to_string()),
            vec![EvidenceCheck::passed("c1", "ver-1", "v2")],
        );
        assert_eq!(report.conclusion, EvidenceConclusion::ExecutionFailed);
    }

    #[test]
    fn report_for_old_version_is_unverifiable() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("c1", "ver-1", "v1")],
        );
        assert_eq!(report.conclusion, EvidenceConclusion::Unverifiable);
    }

    #[test]
    fn verifier_error_is_unverifiable_and_independent_checks_are_kept() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![
                EvidenceCheck::unverifiable("c1", "ver-1", "v2", "verifier threw"),
                EvidenceCheck::passed("c2", "ver-1", "v2").with_evidence("report.md"),
            ],
        );
        assert_eq!(report.conclusion, EvidenceConclusion::Unverifiable);
        assert_eq!(report.checks[0].status, CheckStatus::Unverifiable);
        assert_eq!(report.checks[1].status, CheckStatus::Passed);
    }

    #[test]
    fn required_passed_checks_for_matching_target_are_verified() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            Some("digest-2".to_string()),
            ExecutionState::Confirmed,
            None,
            vec![
                EvidenceCheck::passed("c1", "ver-1", "v2")
                    .with_artifact_digest("digest-2")
                    .with_evidence("file:report.md"),
                EvidenceCheck::not_executed("optional", "ver-1", "v2", "skipped").optional(),
            ],
        );
        assert_eq!(report.conclusion, EvidenceConclusion::Verified);
        let reverified = report.with_reverified_checks(vec![EvidenceCheck::failed(
            "c1",
            "ver-2",
            "v2",
            "assertion failed",
        )]);
        assert_eq!(reverified.conclusion, EvidenceConclusion::Failed);
    }

    #[test]
    fn unknown_execution_state_is_unverifiable_not_failed() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            ExecutionState::Unknown,
            None,
            vec![EvidenceCheck::passed("c1", "ver-1", "v2")],
        );
        assert_eq!(report.conclusion, EvidenceConclusion::Unverifiable);
    }

    #[test]
    fn optional_failed_check_does_not_block_a_verified_required_check() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![
                EvidenceCheck::passed("required", "ver-1", "v2"),
                EvidenceCheck::failed("optional", "ver-1", "v2", "nice to have").optional(),
            ],
        );
        assert_eq!(report.conclusion, EvidenceConclusion::Verified);
    }

    #[test]
    fn deserialized_report_cannot_forge_verified_conclusion() {
        let report: EvidenceReport = serde_json::from_value(serde_json::json!({
            "run_id": "run-1",
            "target_version": "v2",
            "artifact_digest": null,
            "execution_state": "confirmed",
            "tool_error": null,
            "checks": [EvidenceCheck::failed("c1", "ver-1", "v2", "assertion failed")],
            "conclusion": "verified"
        }))
        .unwrap();
        assert_eq!(report.conclusion, EvidenceConclusion::Failed);
    }

    #[tokio::test]
    async fn stores_normalize_a_forged_conclusion_before_persisting() {
        let mut report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::failed(
                "c1",
                "ver-1",
                "v2",
                "assertion failed",
            )],
        );
        report.conclusion = EvidenceConclusion::Verified;
        let memory = MemoryEvidenceReportStore::new();
        memory.save(&report).await.unwrap();
        let loaded = memory.load("run-1").await.unwrap().unwrap();
        assert_eq!(loaded.conclusion, EvidenceConclusion::Failed);
    }

    #[test]
    fn no_checks_is_explicitly_unverified() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            Vec::new(),
        );
        assert_eq!(report.conclusion, EvidenceConclusion::Unverified);
    }

    #[tokio::test]
    async fn file_and_memory_report_stores_round_trip_and_reject_bad_ids() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("c1", "v1", "v2")],
        );
        let memory = MemoryEvidenceReportStore::new();
        memory.save(&report).await.unwrap();
        assert_eq!(memory.load("run-1").await.unwrap(), Some(report.clone()));

        let dir = tempfile::tempdir().unwrap();
        let store = FileEvidenceReportStore::new(dir.path()).unwrap();
        store.save(&report).await.unwrap();
        assert_eq!(store.load("run-1").await.unwrap(), Some(report));
        assert!(matches!(
            store.load("../escape").await,
            Err(EvidenceStoreError::InvalidRunId(_))
        ));
        assert_eq!(store.load("missing").await.unwrap(), None);

        let shared: std::sync::Arc<dyn EvidenceReportStore> = std::sync::Arc::new(store);
        assert!(shared.load("run-1").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn scoped_reports_do_not_overwrite_across_tenants() {
        let report_a = EvidenceReport::assemble(
            "same-run",
            "v1",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("a", "v1", "v1")],
        );
        let report_b = EvidenceReport::assemble(
            "same-run",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::failed("b", "v1", "v2", "wrong")],
        );
        let memory = MemoryEvidenceReportStore::new();
        memory.save_scoped("tenant-a", &report_a).await.unwrap();
        memory.save_scoped("tenant-b", &report_b).await.unwrap();
        assert_eq!(
            memory.load_scoped("tenant-a", "same-run").await.unwrap(),
            Some(report_a.clone())
        );
        assert_eq!(
            memory.load_scoped("tenant-b", "same-run").await.unwrap(),
            Some(report_b.clone())
        );
        assert_eq!(memory.load("same-run").await.unwrap(), None);

        let dir = tempfile::tempdir().unwrap();
        let files = FileEvidenceReportStore::new(dir.path()).unwrap();
        files.save_scoped("tenant-a", &report_a).await.unwrap();
        files.save_scoped("tenant-b", &report_b).await.unwrap();
        assert_eq!(
            files.load_scoped("tenant-a", "same-run").await.unwrap(),
            Some(report_a)
        );
        assert_eq!(
            files.load_scoped("tenant-b", "same-run").await.unwrap(),
            Some(report_b)
        );
        assert_eq!(files.load("same-run").await.unwrap(), None);
    }

    struct UnscopedOnlyStore;

    #[async_trait]
    impl EvidenceReportStore for UnscopedOnlyStore {
        async fn save(&self, _report: &EvidenceReport) -> Result<(), EvidenceStoreError> {
            Ok(())
        }
        async fn load(&self, _run_id: &str) -> Result<Option<EvidenceReport>, EvidenceStoreError> {
            Ok(None)
        }
    }

    #[tokio::test]
    async fn custom_store_without_scoped_support_fails_closed() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v1",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("c1", "v1", "v1")],
        );
        let store: std::sync::Arc<dyn EvidenceReportStore> = std::sync::Arc::new(UnscopedOnlyStore);
        assert!(store.save(&report).await.is_ok());
        // Non-empty scopes still fail closed for stores without scoped support.
        let save_error = store.save_scoped("tenant-a", &report).await.unwrap_err();
        assert!(matches!(save_error, EvidenceStoreError::Unsupported(_)));
        let load_error = store.load_scoped("tenant-a", "run-1").await.unwrap_err();
        assert!(matches!(load_error, EvidenceStoreError::Unsupported(_)));
        // The legacy empty scope (single-tenant/ownerless runs) stays
        // compatible and forwards to the unscoped methods.
        assert!(store.save_scoped("", &report).await.is_ok());
        assert_eq!(store.load_scoped("", "run-1").await.unwrap(), None);
    }

    #[tokio::test]
    async fn file_store_scopes_with_separators_use_distinct_strong_hashes() {
        let report_a = EvidenceReport::assemble(
            "same-run",
            "v1",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("a", "v1", "v1")],
        );
        let report_b = EvidenceReport::assemble(
            "same-run",
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("b", "v1", "v2")],
        );
        let dir = tempfile::tempdir().unwrap();
        let store = FileEvidenceReportStore::new(dir.path()).unwrap();
        let scope_a = "a:b:1:c"; // tenant "a:b", owner "c" (length-prefixed encoding)
        let scope_b = "a:3:b:c"; // tenant "a", owner "b:c"
        store.save_scoped(scope_a, &report_a).await.unwrap();
        store.save_scoped(scope_b, &report_b).await.unwrap();
        assert_eq!(
            store
                .load_scoped(scope_a, "same-run")
                .await
                .unwrap()
                .unwrap()
                .target_version,
            "v1"
        );
        assert_eq!(
            store
                .load_scoped(scope_b, "same-run")
                .await
                .unwrap()
                .unwrap()
                .target_version,
            "v2"
        );
        let json_files = std::fs::read_dir(dir.path())
            .unwrap()
            .filter(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .and_then(|ext| ext.to_str())
                    == Some("json")
            })
            .count();
        assert_eq!(json_files, 2, "distinct scopes must not share one file");
    }

    #[tokio::test]
    async fn scoped_file_report_verifies_scope_and_legacy_raw_json_is_readable() {
        let report = EvidenceReport::assemble(
            "run-1",
            "v1",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("c1", "v1", "v1")],
        );
        let dir = tempfile::tempdir().unwrap();
        let store = FileEvidenceReportStore::new(dir.path()).unwrap();
        // Saved scoped files carry the scope in the JSON envelope.
        store.save_scoped("tenant-a", &report).await.unwrap();
        let scoped_path = store.path_for_scoped("tenant-a", "run-1").unwrap();
        let raw = std::fs::read_to_string(&scoped_path).unwrap();
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(value["scope"].as_str(), Some("tenant-a"));

        // Hand-placing a file with a different scope at tenant-a's path is
        // rejected instead of being returned to tenant-a.
        let wrong = serde_json::to_vec_pretty(&ScopedEvidenceFile {
            scope: "tenant-b".to_string(),
            report: report.clone(),
        })
        .unwrap();
        std::fs::write(&scoped_path, wrong).unwrap();
        let error = store.load_scoped("tenant-a", "run-1").await.unwrap_err();
        assert!(error.to_string().contains("scope mismatch"));

        // Legacy unscoped raw report JSON (no envelope) remains readable.
        let legacy_path = store.path_for_scoped("", "legacy-run").unwrap();
        std::fs::write(&legacy_path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        assert_eq!(store.load("legacy-run").await.unwrap(), Some(report));
        assert_eq!(
            store.load_scoped("", "legacy-run").await.unwrap().is_some(),
            true
        );
    }
}
