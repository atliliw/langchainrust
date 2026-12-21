//! `lc report` commands (0.36.0).

use std::path::Path;

use langchainrust::{ExperimentReport, RegressionRunReport};

/// Renders an experiment report JSON as markdown.
pub fn experiment(input: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(input)?;
    let report: ExperimentReport = serde_json::from_str(&text)?;
    print!("{}", report.to_markdown());
    Ok(())
}

/// Renders a regression run report JSON.
pub fn regression(input: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(input)?;
    let report: RegressionRunReport = serde_json::from_str(&text)?;
    println!("{}", report.outcome.report());
    println!(
        "elapsed_ms={} snapshot={:?} config={:?}",
        report.elapsed_ms, report.snapshot_id, report.config
    );
    Ok(())
}
