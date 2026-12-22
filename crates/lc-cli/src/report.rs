//! `lc report` commands (0.36.0).

use std::path::Path;

use langchainrust::{ExperimentReport, FailureComparisonReport, RegressionRunReport};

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

/// Renders a failure comparison report JSON.
pub fn failure(input: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(input)?;
    let report: FailureComparisonReport = serde_json::from_str(&text)?;
    println!("source_run={}", report.source_run_id);
    println!("snapshot={:?}", report.snapshot_id);
    println!("comparable={}", report.comparable);
    println!(
        "baseline_passed={} (original failure not reproduced if true)",
        report.baseline_passed
    );
    for note in &report.notes {
        println!("note: {note}");
    }
    for variant in &report.variants {
        println!(
            "- {}: {:?} factor={:?} relation={:?} changed={:?} elapsed_ms={}",
            variant.label,
            variant.outcome,
            variant.factor,
            variant.relation,
            variant.changed_keys,
            variant.elapsed_ms
        );
    }
    Ok(())
}
