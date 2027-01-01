//! Authorized offline comparisons across repeated, paired managed runs.

use lc_core::Principal;
use lc_runtime::runs::{DiagnosticComparison, RunService};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// A pair of runs executed with the same case and repetition index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentPair {
    /// Stable case identifier in the dataset.
    pub case: String,
    /// Repetition within the case, starting from zero.
    pub repetition: u32,
    /// Run produced by the baseline configuration.
    pub baseline_run: String,
    /// Run produced by the candidate configuration.
    pub candidate_run: String,
}

/// Versioned manifest joining finished runs to a dataset and two configurations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentManifest {
    /// Manifest schema version. Currently one.
    pub schema_version: u32,
    /// Host-recorded dataset version or content identifier.
    pub dataset: String,
    /// Host-recorded baseline configuration identifier.
    pub baseline: String,
    /// Host-recorded candidate configuration identifier.
    pub candidate: String,
    /// Paired runs. Every run must be used exactly once.
    pub pairs: Vec<ExperimentPair>,
}

/// An experiment validation or authorized export failure.
#[derive(Debug, thiserror::Error)]
pub enum ExperimentError {
    /// Manifest contains missing, ambiguous, or unsupported entries.
    #[error("invalid experiment manifest: {0}")]
    Manifest(&'static str),
    /// A requested run could not be read as the supplied principal.
    #[error("cannot export diagnostics for the {side} run in pair {pair}")]
    Export {
        /// Pair index in the manifest.
        pair: usize,
        /// Side of the pair.
        side: &'static str,
    },
    /// A run is still running or otherwise lacks a terminal phase.
    #[error("the {side} run in pair {pair} is not terminal")]
    NotTerminal {
        /// Pair index in the manifest.
        pair: usize,
        /// Side of the pair.
        side: &'static str,
    },
}

/// Comparison of one repetition using observed diagnostics.
#[derive(Debug, Serialize)]
pub struct ExperimentObservation {
    /// Case and run identities for these measurements.
    pub pair: ExperimentPair,
    /// Evidence, latency, and tool call deltas reported by the runtime.
    pub comparison: DiagnosticComparison,
}

/// Serializable output that retains the manifest and per-repetition evidence.
#[derive(Debug, Serialize)]
pub struct ExperimentReport {
    /// Dataset and configuration IDs used for pairing.
    pub manifest: ExperimentManifest,
    /// One observation per requested repetition.
    pub observations: Vec<ExperimentObservation>,
}

impl ExperimentManifest {
    /// Validate version, size, and uniqueness before requesting any trace.
    pub fn validate(&self) -> Result<(), ExperimentError> {
        const LABEL_BYTES: usize = 256;
        const MAX_PAIRS: usize = 1024;
        let label = |value: &str| !value.trim().is_empty() && value.len() <= LABEL_BYTES;
        if self.schema_version != 1 {
            return Err(ExperimentError::Manifest("unsupported schema version"));
        }
        if !label(&self.dataset)
            || !label(&self.baseline)
            || !label(&self.candidate)
            || self.baseline == self.candidate
        {
            return Err(ExperimentError::Manifest(
                "dataset or configuration identity",
            ));
        }
        if self.pairs.is_empty() || self.pairs.len() > MAX_PAIRS {
            return Err(ExperimentError::Manifest("invalid pair count"));
        }
        let mut cases = BTreeSet::new();
        let mut runs = BTreeSet::new();
        for pair in &self.pairs {
            if !label(&pair.case) || !cases.insert((pair.case.as_str(), pair.repetition)) {
                return Err(ExperimentError::Manifest(
                    "invalid or repeated case repetition",
                ));
            }
            for run in [&pair.baseline_run, &pair.candidate_run] {
                if !label(run) || !runs.insert(run.as_str()) {
                    return Err(ExperimentError::Manifest("invalid or repeated run"));
                }
            }
        }
        Ok(())
    }

    /// Read terminal diagnostics for each pair using the same authorized principal.
    ///
    /// The manifest supplies configuration and dataset labels. Runtime diagnostics
    /// do not independently attest those labels. This function does not rerun tasks.
    pub async fn compare(
        self,
        service: &RunService,
        principal: Option<&Principal>,
    ) -> Result<ExperimentReport, ExperimentError> {
        self.validate()?;
        let mut observations = Vec::with_capacity(self.pairs.len());
        for (index, pair) in self.pairs.iter().enumerate() {
            let baseline =
                terminal(service, principal, index, "baseline", &pair.baseline_run).await?;
            let candidate =
                terminal(service, principal, index, "candidate", &pair.candidate_run).await?;
            let comparison = baseline
                .compare(&candidate)
                .map_err(ExperimentError::Manifest)?;
            observations.push(ExperimentObservation {
                pair: pair.clone(),
                comparison,
            });
        }
        Ok(ExperimentReport {
            manifest: self,
            observations,
        })
    }
}

async fn terminal(
    service: &RunService,
    principal: Option<&Principal>,
    pair: usize,
    side: &'static str,
    run_id: &str,
) -> Result<lc_runtime::runs::RunDiagnostics, ExperimentError> {
    use lc_runtime::progress::TaskPhase;
    let diagnostics = service
        .export_diagnostics_as(run_id, principal)
        .await
        .ok()
        .flatten()
        .ok_or(ExperimentError::Export { pair, side })?;
    if !matches!(
        diagnostics.phase,
        TaskPhase::Succeeded | TaskPhase::Failed | TaskPhase::Cancelled
    ) {
        return Err(ExperimentError::NotTerminal { pair, side });
    }
    Ok(diagnostics)
}

/// A host-redacted case derived from one authorized terminal run.
/// Raw journal payloads and provider credentials are never copied implicitly.
#[derive(Debug, Serialize, Deserialize)]
pub struct RegressionCase {
    /// Content identity including provenance, version and assertions.
    pub digest: String,
    /// Host dataset or environment version.
    pub version: String,
    /// Payload-free trace coordinates.
    pub source: lc_runtime::runs::RunDiagnostics,
    /// Inputs, expected answer and any redacted evidence supplied by the host.
    pub example: lc_evaluation::Example,
}

/// Two evaluation reports for the same versioned example and their differences.
pub struct ReplayReport {
    /// Digest of the source case.
    pub case: String,
    /// Baseline evaluation with per-item failures and usage.
    pub baseline: lc_evaluation::Report,
    /// Candidate evaluation with per-item failures and usage.
    pub candidate: lc_evaluation::Report,
    /// Metric changes and missing samples.
    pub comparison: lc_evaluation::ReportComparison,
}

impl ReplayReport {
    /// Pair one observed candidate score with a human assessment. A missing
    /// prediction or evaluator score must not silently become a negative vote.
    pub fn annotate(
        &self,
        metric: &str,
        threshold: f64,
        human_passed: bool,
    ) -> Result<lc_evaluation::HumanAnnotation, ExperimentError> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(ExperimentError::Manifest("invalid calibration threshold"));
        }
        let score = self
            .candidate
            .per_example
            .first()
            .and_then(|row| row.scores.get(metric))
            .ok_or(ExperimentError::Manifest("candidate metric unavailable"))?;
        Ok(lc_evaluation::HumanAnnotation {
            sample_id: format!("{}:{}:{}", self.case, self.candidate.run_id, metric),
            task_id: Some(self.case.clone()),
            judge_passed: score.pass_above(threshold),
            human_passed,
            judge_score: None,
            human_score: None,
        })
    }
}

/// Replay uses a recorded answer unless the host explicitly supplies a predictor.
pub enum ReplaySource<'a> {
    /// Offline, with no model, credentials or tools.
    Recorded(&'a str),
    /// Explicit opt-in to a configured text application. Host must isolate tools.
    Application(&'a crate::application::AgentApplication<String>),
    /// Explicit host-owned predictor, e.g. a sandboxed application.
    Predictor(&'a dyn lc_evaluation::Predictor),
}

#[async_trait::async_trait]
impl lc_evaluation::Predictor for ReplaySource<'_> {
    async fn predict_with_usage(
        &self,
        input: &str,
    ) -> (
        Result<String, lc_evaluation::EvalError>,
        Option<lc_evaluation::TokenUsage>,
    ) {
        match self {
            Self::Application(app) => {
                Trial::new(ReplaySource::Application(app))
                    .predict_with_usage(input)
                    .await
            }
            Self::Predictor(p) => p.predict_with_usage(input).await,
            Self::Recorded(answer) => (Ok((*answer).to_owned()), None),
        }
    }
    async fn predict(&self, input: &str) -> Result<String, lc_evaluation::EvalError> {
        match self {
            Self::Recorded(answer) => Ok((*answer).to_owned()),
            Self::Application(app) => app.invoke(input).await.map_err(|_| {
                lc_evaluation::EvalError::PredictorError("application invocation failed".into())
            }),
            Self::Predictor(p) => p.predict(input).await,
        }
    }
    async fn begin_run(&self, id: &str) {
        if let Self::Predictor(p) = self {
            p.begin_run(id).await;
        }
    }
    async fn report_token_usage(&self) -> Option<lc_evaluation::TokenUsage> {
        match self {
            Self::Recorded(_) | Self::Application(_) => None,
            Self::Predictor(p) => p.report_token_usage().await,
        }
    }
}

/// Inline provider observations per side. Recorded outputs and custom
/// predictors have no application measurement. See Report.cost for graders
/// and any explicit usage returned by a custom predictor.
#[derive(Debug, serde::Serialize)]
pub struct ReplayUsage {
    /// Planning and settlement observations on the baseline.
    pub baseline: Option<lc_core::observability::measurement::InvocationUsage>,
    /// Planning and settlement observations on the candidate.
    pub candidate: Option<lc_core::observability::measurement::InvocationUsage>,
}

struct Trial<'a> {
    source: ReplaySource<'a>,
    usage: std::sync::Mutex<Option<lc_core::observability::measurement::InvocationUsage>>,
}

impl<'a> Trial<'a> {
    fn new(source: ReplaySource<'a>) -> Self {
        Self {
            source,
            usage: Default::default(),
        }
    }
}

#[async_trait::async_trait]
impl lc_evaluation::Predictor for Trial<'_> {
    async fn predict_with_usage(
        &self,
        input: &str,
    ) -> (
        Result<String, lc_evaluation::EvalError>,
        Option<lc_evaluation::TokenUsage>,
    ) {
        if let ReplaySource::Predictor(p) = &self.source {
            return p.predict_with_usage(input).await;
        }
        let result = self.predict(input).await;
        (result, self.report_token_usage().await)
    }
    async fn begin_run(&self, id: &str) {
        self.source.begin_run(id).await;
    }
    async fn predict(&self, input: &str) -> Result<String, lc_evaluation::EvalError> {
        if matches!(self.source, ReplaySource::Application(_)) {
            let (result, measured) =
                lc_core::observability::measurement::measure_invocation(self.source.predict(input))
                    .await;
            *self.usage.lock().unwrap_or_else(|e| e.into_inner()) = Some(measured);
            result
        } else {
            self.source.predict(input).await
        }
    }
    async fn report_token_usage(&self) -> Option<lc_evaluation::TokenUsage> {
        if !matches!(self.source, ReplaySource::Application(_)) {
            return self.source.report_token_usage().await;
        }
        let guard = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        let m = guard.as_ref()?;
        (m.plans > 0 && m.unmetered == 0).then_some(lc_evaluation::TokenUsage {
            prompt_tokens: m.prompt_tokens,
            completion_tokens: m.completion_tokens,
            // A router may have used different models across attempts.
            model: None,
        })
    }
}

impl RegressionCase {
    /// Derive a case after authorization. The host chooses the sanitized input,
    /// assertions and environment snapshot identifiers from authorized events.
    pub async fn capture(
        service: &RunService,
        principal: Option<&Principal>,
        run: &str,
        version: &str,
        redact: impl FnOnce(
            &[lc_agents::durable::RunEvent],
        ) -> Result<lc_evaluation::Example, ExperimentError>,
    ) -> Result<Self, ExperimentError> {
        if version.trim().is_empty() || version.len() > 256 {
            return Err(ExperimentError::Manifest("invalid dataset version"));
        }
        let source = terminal(service, principal, 0, "source", run).await?;
        let events =
            service
                .events_as(run, principal)
                .await
                .map_err(|_| ExperimentError::Export {
                    pair: 0,
                    side: "source",
                })?;
        // An annotation or reconciliation can still advance a terminal run.
        // Never bind a newer event payload to older diagnostic coordinates.
        if events.iter().any(|event| event.run_id != run)
            || events
                .iter()
                .map(|event| event.seq.saturating_add(1))
                .max()
                .unwrap_or(0)
                != source.journal_version
        {
            return Err(ExperimentError::Manifest(
                "journal changed during capture; retry export",
            ));
        }
        let example = redact(&events)?;
        let mut case = Self {
            source,
            example,
            version: version.into(),
            digest: String::new(),
        };
        case.digest = case.fingerprint()?;
        Ok(case)
    }
    fn fingerprint(&self) -> Result<String, ExperimentError> {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(&("case/v1", &self.source, &self.version, &self.example))
            .map_err(|_| ExperimentError::Manifest("invalid case"))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    /// Compare two recorded responses using a local exact-match assertion.
    pub async fn compare_recordings(
        &self,
        baseline: &str,
        candidate: &str,
    ) -> Result<ReplayReport, ExperimentError> {
        self.evaluate(
            &lc_evaluation::EvalRunner::new(vec![Box::new(lc_evaluation::ExactMatch)]),
            ReplaySource::Recorded(baseline),
            ReplaySource::Recorded(candidate),
        )
        .await
    }

    /// Execute both sides with explicit evaluators. Predictor and grader failures
    /// remain in their respective reports. Use only approved fixtures for live calls.
    pub async fn evaluate(
        &self,
        runner: &lc_evaluation::EvalRunner,
        baseline: ReplaySource<'_>,
        candidate: ReplaySource<'_>,
    ) -> Result<ReplayReport, ExperimentError> {
        self.evaluate_metered(runner, baseline, candidate)
            .await
            .map(|(report, _)| report)
    }

    /// Compare the same redacted case and retain independent usage observations.
    /// Unmetered attempts and unsettled reservations must not be priced as zero.
    pub async fn evaluate_metered(
        &self,
        runner: &lc_evaluation::EvalRunner,
        baseline: ReplaySource<'_>,
        candidate: ReplaySource<'_>,
    ) -> Result<(ReplayReport, ReplayUsage), ExperimentError> {
        if self.fingerprint()? != self.digest {
            return Err(ExperimentError::Manifest("case content changed"));
        }
        let dataset = lc_evaluation::Dataset::new(vec![self.example.clone()]);
        let left = Trial::new(baseline);
        let right = Trial::new(candidate);
        let (baseline, candidate) = runner
            .run_pair(&dataset, &left, &right)
            .await
            .map_err(|_| ExperimentError::Manifest("paired evaluation failed"))?;
        let comparison = lc_evaluation::compare_reports(&baseline, &candidate, 0.0);
        let measurements = ReplayUsage {
            baseline: left.usage.into_inner().unwrap_or_else(|e| e.into_inner()),
            candidate: right.usage.into_inner().unwrap_or_else(|e| e.into_inner()),
        };
        Ok((
            ReplayReport {
                case: self.digest.clone(),
                baseline,
                candidate,
                comparison,
            },
            measurements,
        ))
    }
}
