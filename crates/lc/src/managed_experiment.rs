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
