//! From-run regression cases (0.36.0, opt-in).
//!
//! A case records the task input, caller-confirmed business assertions, optional
//! feedback references and an environment-snapshot reference. The recorded
//! answer is diagnostic evidence, never the expected result. Running a case
//! creates a fresh agent; assertions decide pass/fail.
//!
//! The framework cannot reconstruct an environment that was never captured.
//! Missing inputs or snapshots produce an explicit `NotExecutable` result with
//! the material list the caller must supply.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use lc_agents::durable::{LocalWorkspaceAdapter, RunJournal};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::durable_eval::annotate_run;

/// Current regression-case schema version.
pub const REGRESSION_SCHEMA_VERSION: u32 = 1;

/// One assertion confirmed by the application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RegressionAssertion {
    /// Output must contain this text.
    Contains {
        /// Required substring.
        text: String,
    },
    /// Output must equal this text exactly.
    Exact {
        /// Required output.
        text: String,
    },
    /// Output must start with this text.
    StartsWith {
        /// Required prefix.
        text: String,
    },
    /// A file must exist in the restored workspace.
    FileExists {
        /// Workspace-relative path.
        path: String,
    },
    /// A file in the restored workspace must contain text.
    FileContains {
        /// Workspace-relative path.
        path: String,
        /// Required text.
        text: String,
    },
    /// An application-defined business assertion.
    Custom {
        /// Stable verifier key.
        key: String,
        /// Verifier-specific configuration.
        #[serde(default)]
        config: serde_json::Value,
    },
}

impl RegressionAssertion {
    /// Returns `true` when `output` satisfies the assertion.
    pub fn passes(&self, output: &str) -> bool {
        match self {
            Self::Contains { text } => output.contains(text),
            Self::Exact { text } => output == text,
            Self::StartsWith { text } => output.starts_with(text),
            Self::FileExists { .. } | Self::FileContains { .. } | Self::Custom { .. } => false,
        }
    }

    /// Human-readable form used in failure reports.
    pub fn describe(&self) -> String {
        match self {
            Self::Contains { text } => format!("contains {text:?}"),
            Self::Exact { text } => format!("equals {text:?}"),
            Self::StartsWith { text } => format!("starts with {text:?}"),
            Self::FileExists { path } => format!("workspace file {path:?} exists"),
            Self::FileContains { path, text } => {
                format!("workspace file {path:?} contains {text:?}")
            }
            Self::Custom { key, .. } => format!("custom assertion {key:?}"),
        }
    }
}

/// Caller-owned environment snapshot reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentSnapshotRef {
    /// Stable snapshot id understood by the caller's environment adapter.
    pub id: String,
    /// Human description (toolchain, repository state, simulated services).
    pub description: String,
    /// Artifacts the adapter must provide to reproduce the environment.
    #[serde(default)]
    pub artifacts: Vec<String>,
}

/// One persisted regression case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegressionCase {
    /// Schema version.
    pub schema_version: u32,
    /// Stable case id.
    pub case_id: String,
    /// Run this case was derived from.
    pub source_run_id: String,
    /// Optional event sequence in the source run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_seq: Option<u64>,
    /// Feedback records that motivated the case.
    #[serde(default)]
    pub feedback_ids: Vec<String>,
    /// Task input captured from `RunStarted`.
    pub input: String,
    /// Environment snapshot, when one was captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<EnvironmentSnapshotRef>,
    /// Business assertions; at least one is required to run.
    pub assertions: Vec<RegressionAssertion>,
    /// Creation time (Unix ms).
    pub created_at_ms: u64,
}

/// Failure to build or persist a case.
#[derive(Debug, thiserror::Error)]
pub enum RegressionError {
    /// The source run could not be read.
    #[error("regression source: {0}")]
    Source(String),
    /// The required input was not recorded.
    #[error("source run has no usable task input")]
    MissingInput,
    /// No assertions were supplied.
    #[error("a regression case needs at least one assertion")]
    MissingAssertions,
    /// Storage failure.
    #[error("regression store: {0}")]
    Store(String),
}

/// Pre-run readiness result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseReadiness {
    /// `true` when the case can run.
    pub ready: bool,
    /// Missing material when not ready.
    pub missing: Vec<String>,
}

/// Result of one regression run.
#[derive(Debug, Clone, PartialEq)]
pub enum RegressionOutcome {
    /// Every assertion passed.
    Passed {
        /// Fresh output.
        output: String,
    },
    /// At least one business assertion failed.
    Failed {
        /// Fresh output.
        output: String,
        /// Assertions that failed.
        failed: Vec<String>,
    },
    /// The case cannot run until the listed material is supplied.
    NotExecutable {
        /// Missing inputs/snapshots or a factory failure.
        reasons: Vec<String>,
    },
}

impl RegressionOutcome {
    /// CI-friendly status.
    pub fn status(&self) -> &'static str {
        match self {
            Self::Passed { .. } => "passed",
            Self::Failed { .. } => "failed",
            Self::NotExecutable { .. } => "not_executable",
        }
    }
}

/// Agent used to re-run one case. The factory must create a fresh isolated
/// instance; the framework does not share state between cases.
#[async_trait]
pub trait RegressionAgent: Send + Sync {
    /// Runs `input` using the workspace restored by the framework.
    async fn run(&self, input: &str, workspace: &Path) -> Result<String, String>;
}

/// Factory for fresh regression agents.
pub trait RegressionAgentFactory: Send + Sync {
    /// Creates an agent for `case`.
    fn create(&self, case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String>;
}

/// Evaluates a caller-defined business assertion against the output and the
/// isolated restored workspace.
pub trait RegressionVerifier: Send + Sync {
    /// Returns whether the custom assertion passed or an evaluation error.
    fn verify(
        &self,
        key: &str,
        config: &serde_json::Value,
        output: &str,
        workspace: &Path,
    ) -> Result<bool, String>;
}

/// Handles built-in text and workspace-file assertions. Custom assertions
/// return an error and require an application-provided [`RegressionVerifier`].
#[derive(Debug, Default, Clone, Copy)]
pub struct StandardRegressionVerifier;

impl RegressionVerifier for StandardRegressionVerifier {
    fn verify(
        &self,
        key: &str,
        _config: &serde_json::Value,
        _output: &str,
        _workspace: &Path,
    ) -> Result<bool, String> {
        Err(format!(
            "no custom regression verifier registered for {key:?}"
        ))
    }
}

impl RegressionCase {
    /// Builds a case from a durable run. The recorded output is not used.
    pub async fn from_run(
        journal: Arc<dyn RunJournal>,
        run_id: &str,
        case_id: impl Into<String>,
        assertions: Vec<RegressionAssertion>,
        snapshot: Option<EnvironmentSnapshotRef>,
        feedback_ids: Vec<String>,
    ) -> Result<Self, RegressionError> {
        if assertions.is_empty() {
            return Err(RegressionError::MissingAssertions);
        }
        let run = annotate_run(journal, run_id)
            .await
            .map_err(|error| RegressionError::Source(error.to_string()))?;
        let input = run
            .input
            .map(|input| input.raw)
            .filter(|input| !input.trim().is_empty())
            .ok_or(RegressionError::MissingInput)?;
        Ok(Self {
            schema_version: REGRESSION_SCHEMA_VERSION,
            case_id: case_id.into(),
            source_run_id: run_id.to_string(),
            source_seq: None,
            feedback_ids,
            input,
            snapshot,
            assertions,
            created_at_ms: now_ms(),
        })
    }

    /// Reports what is missing before a run.
    pub fn readiness(&self) -> CaseReadiness {
        let mut missing = Vec::new();
        if self.input.trim().is_empty() {
            missing.push("task input".to_string());
        }
        if self.assertions.is_empty() {
            missing.push("at least one assertion".to_string());
        }
        if self.snapshot.is_none() {
            missing.push("environment snapshot".to_string());
        }
        CaseReadiness {
            ready: missing.is_empty(),
            missing,
        }
    }
}

/// Case persistence contract.
#[async_trait]
pub trait RegressionCaseStore: Send + Sync {
    /// Stores or replaces a case by id.
    async fn put(&self, case: RegressionCase) -> Result<(), RegressionError>;
    /// Loads a case.
    async fn get(&self, case_id: &str) -> Result<Option<RegressionCase>, RegressionError>;
    /// Lists all cases, oldest first.
    async fn list(&self) -> Result<Vec<RegressionCase>, RegressionError>;
}

/// Process-local store.
#[derive(Default)]
pub struct MemoryRegressionCaseStore {
    cases: Mutex<std::collections::HashMap<String, RegressionCase>>,
}

impl MemoryRegressionCaseStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl RegressionCaseStore for MemoryRegressionCaseStore {
    async fn put(&self, case: RegressionCase) -> Result<(), RegressionError> {
        self.cases.lock().await.insert(case.case_id.clone(), case);
        Ok(())
    }

    async fn get(&self, case_id: &str) -> Result<Option<RegressionCase>, RegressionError> {
        Ok(self.cases.lock().await.get(case_id).cloned())
    }

    async fn list(&self) -> Result<Vec<RegressionCase>, RegressionError> {
        let mut cases: Vec<_> = self.cases.lock().await.values().cloned().collect();
        sort_cases(&mut cases);
        Ok(cases)
    }
}

/// Single-machine file store, one JSON file per case.
pub struct FileRegressionCaseStore {
    dir: PathBuf,
}

impl FileRegressionCaseStore {
    /// Opens or creates the directory.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, RegressionError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|error| {
            RegressionError::Store(format!("create {}: {error}", dir.display()))
        })?;
        Ok(Self { dir })
    }

    fn path(&self, case_id: &str) -> PathBuf {
        self.dir.join(format!("{}.json", encode_id(case_id)))
    }
}

#[async_trait]
impl RegressionCaseStore for FileRegressionCaseStore {
    async fn put(&self, case: RegressionCase) -> Result<(), RegressionError> {
        let path = self.path(&case.case_id);
        let tmp = self.dir.join(format!(".{}.tmp", encode_id(&case.case_id)));
        let bytes = serde_json::to_vec_pretty(&case)
            .map_err(|error| RegressionError::Store(error.to_string()))?;
        tokio::fs::write(&tmp, &bytes)
            .await
            .map_err(|error| RegressionError::Store(format!("write {}: {error}", tmp.display())))?;
        tokio::fs::rename(&tmp, &path)
            .await
            .map_err(|error| RegressionError::Store(format!("publish {}: {error}", path.display())))
    }

    async fn get(&self, case_id: &str) -> Result<Option<RegressionCase>, RegressionError> {
        read_case(&self.path(case_id)).await
    }

    async fn list(&self) -> Result<Vec<RegressionCase>, RegressionError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            RegressionError::Store(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut cases = Vec::new();
        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|error| RegressionError::Store(error.to_string()))?
        {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            if let Some(case) = read_case(&path).await? {
                cases.push(case);
            }
        }
        sort_cases(&mut cases);
        Ok(cases)
    }
}

/// Runs a stored case against a fresh agent.
pub struct RegressionRunner;

impl RegressionRunner {
    /// Restores the saved workspace to a fresh directory and executes `case`.
    /// The directory is removed after the agent and assertions finish.
    pub async fn run(
        case: &RegressionCase,
        factory: &dyn RegressionAgentFactory,
        adapter: &LocalWorkspaceAdapter,
        workspace_root: &Path,
        custom_verifier: &dyn RegressionVerifier,
    ) -> RegressionOutcome {
        let readiness = case.readiness();
        if !readiness.ready {
            return RegressionOutcome::NotExecutable {
                reasons: readiness.missing,
            };
        }
        let snapshot_ref = case.snapshot.as_ref().expect("readiness checked snapshot");
        let snapshot = match adapter.load(&snapshot_ref.id) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                return RegressionOutcome::NotExecutable {
                    reasons: vec![format!("environment snapshot could not be loaded: {error}")],
                }
            }
        };
        if snapshot.run_id != case.source_run_id {
            return RegressionOutcome::NotExecutable {
                reasons: vec![format!(
                    "snapshot belongs to run {:?}, case came from {:?}",
                    snapshot.run_id, case.source_run_id
                )],
            };
        }
        let agent = match factory.create(case) {
            Ok(agent) => agent,
            Err(error) => {
                return RegressionOutcome::NotExecutable {
                    reasons: vec![format!("agent factory failed: {error}")],
                };
            }
        };
        let run_root = workspace_root.join("regression-workspaces");
        if let Err(error) = std::fs::create_dir_all(&run_root) {
            return RegressionOutcome::NotExecutable {
                reasons: vec![format!("create regression workspace root: {error}")],
            };
        }
        let destination =
            run_root.join(format!("{}-{}", encode_id(&case.case_id), unique_suffix()));
        if let Err(error) = adapter.restore(&snapshot, &destination) {
            return RegressionOutcome::NotExecutable {
                reasons: vec![format!("restore isolated regression workspace: {error}")],
            };
        }
        let output_result = agent.run(&case.input, &destination).await;
        let verification = match &output_result {
            Ok(output) => case
                .assertions
                .iter()
                .map(|assertion| {
                    evaluate_assertion(assertion, output, &destination, custom_verifier)
                        .map(|passed| (assertion, passed))
                })
                .collect::<Result<Vec<_>, _>>(),
            Err(_) => Ok(Vec::new()),
        };
        let cleanup = std::fs::remove_dir_all(&destination);
        if let Err(error) = cleanup {
            return RegressionOutcome::NotExecutable {
                reasons: vec![format!("clean regression workspace: {error}")],
            };
        }
        let output = match output_result {
            Ok(output) => output,
            Err(error) => {
                return RegressionOutcome::NotExecutable {
                    reasons: vec![format!("agent failed: {error}")],
                };
            }
        };
        let results = match verification {
            Ok(results) => results,
            Err(error) => {
                return RegressionOutcome::NotExecutable {
                    reasons: vec![format!(
                        "regression assertion could not be evaluated: {error}"
                    )],
                }
            }
        };
        let failed: Vec<String> = results
            .into_iter()
            .filter(|(_, passed)| !passed)
            .map(|(assertion, _)| assertion.describe())
            .collect();
        if failed.is_empty() {
            RegressionOutcome::Passed { output }
        } else {
            RegressionOutcome::Failed { output, failed }
        }
    }
}

fn evaluate_assertion(
    assertion: &RegressionAssertion,
    output: &str,
    workspace: &Path,
    custom_verifier: &dyn RegressionVerifier,
) -> Result<bool, String> {
    match assertion {
        RegressionAssertion::Contains { .. }
        | RegressionAssertion::Exact { .. }
        | RegressionAssertion::StartsWith { .. } => Ok(assertion.passes(output)),
        RegressionAssertion::FileExists { path } => {
            let path = safe_workspace_file(workspace, path)?;
            match std::fs::symlink_metadata(path) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    Err("workspace assertions do not follow symbolic links".to_string())
                }
                Ok(metadata) => Ok(metadata.is_file() || metadata.is_dir()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
                Err(error) => Err(error.to_string()),
            }
        }
        RegressionAssertion::FileContains { path, text } => {
            let path = safe_workspace_file(workspace, path)?;
            let metadata = std::fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
            if metadata.file_type().is_symlink() || !metadata.is_file() {
                return Err("file content assertion requires a regular, non-symlink file".into());
            }
            let content = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
            Ok(content.contains(text))
        }
        RegressionAssertion::Custom { key, config } => {
            custom_verifier.verify(key, config, output, workspace)
        }
    }
}

fn safe_workspace_file(workspace: &Path, relative: &str) -> Result<PathBuf, String> {
    let relative = Path::new(relative);
    if relative.as_os_str().is_empty()
        || relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
    {
        return Err("assertion path must be a non-empty workspace-relative path".to_string());
    }
    let canonical_workspace = workspace
        .canonicalize()
        .map_err(|error| format!("workspace: {error}"))?;
    let mut current = canonical_workspace.clone();
    // Check every component: an intermediate directory symlink must not let an
    // assertion read outside the restored workspace.
    for component in relative.components() {
        let std::path::Component::Normal(part) = component else {
            return Err("assertion path must be a non-empty workspace-relative path".to_string());
        };
        current.push(part);
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err("workspace assertions do not follow symbolic links".to_string());
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // Let the caller distinguish "missing" (FileExists -> false)
                // from an evaluation failure.
                return Ok(current);
            }
            Err(error) => return Err(error.to_string()),
        }
    }
    // Resolve the final path as well; this also catches Windows junctions /
    // reparse points that `is_symlink` does not report.
    let resolved = current.canonicalize().map_err(|error| error.to_string())?;
    if !resolved.starts_with(&canonical_workspace) {
        return Err(format!(
            "assertion path escapes the workspace: {}",
            current.display()
        ));
    }
    Ok(resolved)
}

fn sort_cases(cases: &mut [RegressionCase]) {
    cases.sort_by(|left, right| {
        left.created_at_ms
            .cmp(&right.created_at_ms)
            .then_with(|| left.case_id.cmp(&right.case_id))
    });
}

async fn read_case(path: &Path) -> Result<Option<RegressionCase>, RegressionError> {
    match tokio::fs::read(path).await {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|error| RegressionError::Store(format!("parse {}: {error}", path.display()))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(RegressionError::Store(format!(
            "read {}: {error}",
            path.display()
        ))),
    }
}

fn encode_id(id: &str) -> String {
    let mut encoded = String::with_capacity(id.len() * 2);
    for byte in id.as_bytes() {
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
        "{}-{nanos}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::durable::{MemoryRunJournal, RunEventKind, RunHandle};

    async fn source_run() -> Arc<dyn RunJournal> {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "source-run");
        handle
            .append(RunEventKind::RunStarted {
                input: "build the crate".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunFinished {
                output: "old answer".to_string(),
                tool_calls: 0,
                tokens: None,
            })
            .await
            .unwrap();
        journal
    }

    struct EchoAgent;
    #[async_trait]
    impl RegressionAgent for EchoAgent {
        async fn run(&self, input: &str, _workspace: &Path) -> Result<String, String> {
            Ok(format!("{input}:ok"))
        }
    }

    struct Factory;
    impl RegressionAgentFactory for Factory {
        fn create(&self, _case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Ok(Arc::new(EchoAgent))
        }
    }

    struct FixtureVerifier;

    impl RegressionVerifier for FixtureVerifier {
        fn verify(
            &self,
            key: &str,
            config: &serde_json::Value,
            output: &str,
            workspace: &Path,
        ) -> Result<bool, String> {
            if key != "simulated-build" {
                return Err(format!("unknown verifier key: {key}"));
            }
            Ok(config["expected"] == "success"
                && output.ends_with(":ok")
                && workspace.join("Cargo.toml").is_file())
        }
    }

    fn environment(dir: &Path) -> (LocalWorkspaceAdapter, EnvironmentSnapshotRef) {
        let adapter = LocalWorkspaceAdapter::new(dir.join("managed")).unwrap();
        let workspace = dir.join("managed/source");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("Cargo.toml"), "rust-version = \"1.85\"").unwrap();
        let snapshot = adapter
            .capture("source-run", 0, "rust-1.85", &workspace)
            .unwrap();
        (
            adapter,
            EnvironmentSnapshotRef {
                id: snapshot.id,
                description: "rust 1.85".to_string(),
                artifacts: vec!["Cargo.toml".to_string()],
            },
        )
    }

    #[tokio::test]
    async fn cases_survive_reopen_and_report_pass_fail() {
        let dir = tempfile::tempdir().unwrap();
        let (adapter, snapshot) = environment(dir.path());
        let case = RegressionCase::from_run(
            source_run().await,
            "source-run",
            "msrv-case",
            vec![
                RegressionAssertion::Contains {
                    text: ":ok".to_string(),
                },
                RegressionAssertion::FileContains {
                    path: "Cargo.toml".to_string(),
                    text: "1.85".to_string(),
                },
                RegressionAssertion::Custom {
                    key: "simulated-build".to_string(),
                    config: serde_json::json!({"expected": "success"}),
                },
            ],
            Some(snapshot),
            vec!["f-1".to_string()],
        )
        .await
        .unwrap();
        assert_eq!(case.input, "build the crate");

        let store = FileRegressionCaseStore::new(dir.path().join("cases")).unwrap();
        store.put(case.clone()).await.unwrap();
        drop(store);
        let reopened = FileRegressionCaseStore::new(dir.path().join("cases")).unwrap();
        let loaded = reopened.get("msrv-case").await.unwrap().unwrap();
        assert_eq!(loaded, case);

        assert!(matches!(
            RegressionRunner::run(&loaded, &Factory, &adapter, dir.path(), &FixtureVerifier,).await,
            RegressionOutcome::Passed { .. }
        ));
        let mut failing = loaded.clone();
        failing.assertions = vec![RegressionAssertion::Exact {
            text: "never".to_string(),
        }];
        assert!(matches!(
            RegressionRunner::run(
                &failing,
                &Factory,
                &adapter,
                dir.path(),
                &StandardRegressionVerifier,
            )
            .await,
            RegressionOutcome::Failed { .. }
        ));
    }

    #[tokio::test]
    async fn missing_snapshot_is_reported_before_running() {
        let mut case = RegressionCase::from_run(
            source_run().await,
            "source-run",
            "no-snapshot",
            vec![RegressionAssertion::Contains {
                text: "x".to_string(),
            }],
            None,
            Vec::new(),
        )
        .await
        .unwrap();
        case.snapshot = None;
        let dir = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(dir.path().join("managed")).unwrap();
        let outcome = RegressionRunner::run(
            &case,
            &Factory,
            &adapter,
            dir.path(),
            &StandardRegressionVerifier,
        )
        .await;
        match outcome {
            RegressionOutcome::NotExecutable { reasons } => {
                assert!(reasons.iter().any(|reason| reason.contains("snapshot")));
            }
            other => panic!("expected NotExecutable, got {other:?}"),
        }
    }

    /// 0.36.0 integration: a custom verifier can run a real toolchain command
    /// against the restored workspace, not just inspect strings.
    #[tokio::test]
    async fn custom_verifier_can_run_a_real_build() {
        use std::path::PathBuf;

        struct WritingAgent;
        #[async_trait]
        impl RegressionAgent for WritingAgent {
            async fn run(&self, input: &str, workspace: &Path) -> Result<String, String> {
                std::fs::write(workspace.join("main.rs"), "fn main() { let _ = 1 + 1; }")
                    .map_err(|error| error.to_string())?;
                Ok(format!("{input}:ok"))
            }
        }

        struct WritingFactory;
        impl RegressionAgentFactory for WritingFactory {
            fn create(&self, _case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
                Ok(Arc::new(WritingAgent))
            }
        }

        struct BuildVerifier {
            rustc: PathBuf,
        }
        impl RegressionVerifier for BuildVerifier {
            fn verify(
                &self,
                key: &str,
                _config: &serde_json::Value,
                _output: &str,
                workspace: &Path,
            ) -> Result<bool, String> {
                if key != "real-rustc" {
                    return Err(format!("unknown verifier key: {key}"));
                }
                let output = std::process::Command::new(&self.rustc)
                    .current_dir(workspace)
                    .args([
                        "--edition",
                        "2021",
                        "--emit=metadata",
                        "main.rs",
                        "-o",
                        "main.rmeta",
                    ])
                    .output()
                    .map_err(|error| error.to_string())?;
                Ok(output.status.success())
            }
        }

        // Resolve the rustc running these tests, so the restored workspace (outside
        // this repository) does not depend on a global toolchain default.
        let sysroot = std::process::Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .unwrap();
        assert!(sysroot.status.success());
        let rustc = PathBuf::from(String::from_utf8_lossy(&sysroot.stdout).trim())
            .join("bin")
            .join(if cfg!(windows) { "rustc.exe" } else { "rustc" });
        assert!(rustc.is_file(), "rustc not found at {}", rustc.display());

        let dir = tempfile::tempdir().unwrap();
        let (adapter, snapshot) = environment(dir.path());
        let case = RegressionCase::from_run(
            source_run().await,
            "source-run",
            "build-case",
            vec![
                RegressionAssertion::Contains {
                    text: ":ok".to_string(),
                },
                RegressionAssertion::Custom {
                    key: "real-rustc".to_string(),
                    config: serde_json::json!({}),
                },
            ],
            Some(snapshot),
            Vec::new(),
        )
        .await
        .unwrap();
        let outcome = RegressionRunner::run(
            &case,
            &WritingFactory,
            &adapter,
            dir.path(),
            &BuildVerifier { rustc },
        )
        .await;
        assert!(
            matches!(outcome, RegressionOutcome::Passed { .. }),
            "{outcome:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn file_assertions_do_not_follow_directory_symlinks() {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().join("work");
        std::fs::create_dir_all(&workspace).unwrap();
        let outside = root.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), "secret").unwrap();
        std::os::unix::fs::symlink(&outside, workspace.join("link")).unwrap();

        let error = evaluate_assertion(
            &RegressionAssertion::FileContains {
                path: "link/secret.txt".to_string(),
                text: "secret".to_string(),
            },
            "",
            &workspace,
            &StandardRegressionVerifier,
        )
        .unwrap_err();
        assert!(
            error.contains("symbolic") || error.contains("escapes"),
            "{error}"
        );
    }

    const CHILD_DIR: &str = "LC_REGRESSION_CHILD_DIR";

    /// Runs inside the child process spawned by
    /// `stored_case_runs_in_a_fresh_process`. Returns immediately in the parent.
    #[tokio::test]
    async fn cross_process_child_reruns_a_stored_case() {
        let Some(dir) = std::env::var_os(CHILD_DIR) else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let store = FileRegressionCaseStore::new(dir.join("cases")).unwrap();
        let case = store.get("msrv-case").await.unwrap().expect("stored case");
        let adapter = LocalWorkspaceAdapter::new(dir.join("managed")).unwrap();
        let outcome =
            RegressionRunner::run(&case, &Factory, &adapter, &dir, &FixtureVerifier).await;
        assert!(
            matches!(outcome, RegressionOutcome::Passed { .. }),
            "{outcome:?}"
        );
    }

    /// 0.36.0 acceptance: a saved case survives a real process restart. The
    /// child process reopens the file store and the workspace snapshot and
    /// reruns the same case.
    #[tokio::test]
    async fn stored_case_runs_in_a_fresh_process() {
        let dir = tempfile::tempdir().unwrap();
        let (_adapter, snapshot) = environment(dir.path());
        let case = RegressionCase::from_run(
            source_run().await,
            "source-run",
            "msrv-case",
            vec![
                RegressionAssertion::Contains {
                    text: ":ok".to_string(),
                },
                RegressionAssertion::FileContains {
                    path: "Cargo.toml".to_string(),
                    text: "1.85".to_string(),
                },
            ],
            Some(snapshot),
            Vec::new(),
        )
        .await
        .unwrap();
        let store = FileRegressionCaseStore::new(dir.path().join("cases")).unwrap();
        store.put(case).await.unwrap();

        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "regression::tests::cross_process_child_reruns_a_stored_case",
                "--nocapture",
            ])
            .env(CHILD_DIR, dir.path())
            .status()
            .unwrap();
        assert!(
            status.success(),
            "the child process must rerun the stored case: {status}"
        );
    }
}
