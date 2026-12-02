//! `lc ledger` — inspect a run's decision ledger.

use std::path::Path;

use langchainrust::{DecisionKind, RunLedger};
use lc_observability::JsonLinesLedger;

/// Prints the decision chain recorded for `run_id` under `dir`.
pub async fn show(dir: &Path, run_id: &str) -> Result<(), Box<dyn std::error::Error>> {
    let ledger = JsonLinesLedger::new(dir).await?;
    let events = ledger.load(run_id).await?;

    if events.is_empty() {
        println!(
            "no decisions recorded for run '{run_id}' in {}",
            dir.display()
        );
        return Ok(());
    }

    println!("run {run_id}");
    for event in events {
        let from = event.from.unwrap_or_default();
        let to = event.to.unwrap_or_default();
        let reason = event.reason.unwrap_or_default();
        let mut line = format!(
            "[{:>4}] {:<14} {:<7} {} -> {}",
            event.seq,
            event.orchestrator,
            event.kind.label(),
            if from.is_empty() { "-" } else { &from },
            if to.is_empty() { "-" } else { &to },
        );
        if !reason.is_empty() {
            line.push_str(&format!("  ({reason})"));
        }
        if let Some(error) = event.error {
            line.push_str(&format!("  error: {error}"));
        }
        println!("{line}");
    }
    Ok(())
}

/// Prints a plain-language narrative of the decision chain.
pub async fn explain(dir: &Path, run_id: &str) -> Result<(), Box<dyn std::error::Error>> {
    let ledger = JsonLinesLedger::new(dir).await?;
    let events = ledger.load(run_id).await?;

    if events.is_empty() {
        println!(
            "no decisions recorded for run '{run_id}' in {}",
            dir.display()
        );
        return Ok(());
    }

    let mut errors = 0usize;
    println!("Run {run_id} — {} recorded decision(s):", events.len());
    for event in &events {
        let from = event.from.as_deref().unwrap_or("-");
        let to = event.to.as_deref().unwrap_or("-");
        let reason = event
            .reason
            .as_deref()
            .filter(|reason| !reason.is_empty())
            .map(|reason| format!(" ({reason})"))
            .unwrap_or_default();

        let line = match event.kind {
            DecisionKind::Route => {
                format!("  {}. {from} routed to {to}{reason}", event.seq)
            }
            DecisionKind::Handoff => {
                format!("  {}. {from} handed control to {to}{reason}", event.seq)
            }
            DecisionKind::Select => {
                format!(
                    "  {}. {} selected {to} to speak{reason}",
                    event.seq, event.orchestrator
                )
            }
            DecisionKind::Speak => {
                let hash = event.output_hash.as_deref().unwrap_or("-");
                format!("  {}. {from} spoke (output {hash})", event.seq)
            }
            DecisionKind::Stage => {
                let hash = event.output_hash.as_deref().unwrap_or("-");
                format!(
                    "  {}. {} completed stage {} (output {hash})",
                    event.seq, event.orchestrator, event.round
                )
            }
            DecisionKind::FanOut => {
                format!("  {}. {} fanned out to {to}", event.seq, event.orchestrator)
            }
            DecisionKind::Plan => {
                format!(
                    "  {}. {} planned {to}{reason}",
                    event.seq, event.orchestrator
                )
            }
            DecisionKind::Attempt => {
                format!(
                    "  {}. {} attempt {}{reason}",
                    event.seq, event.orchestrator, event.round
                )
            }
            DecisionKind::Finish => {
                format!("  {}. {} finished", event.seq, event.orchestrator)
            }
            DecisionKind::Interrupt => {
                format!(
                    "  {}. {} suspended for input",
                    event.seq, event.orchestrator
                )
            }
            DecisionKind::Error => {
                errors += 1;
                let error = event.error.as_deref().unwrap_or("unknown error");
                format!("  {}. ERROR in {}: {error}", event.seq, event.orchestrator)
            }
            _ => format!("  {}. {} {:?}", event.seq, event.orchestrator, event.kind),
        };
        println!("{line}");
    }

    if errors > 0 {
        println!("Recorded {errors} error event(s).");
    } else {
        println!("No error events were recorded.");
    }
    Ok(())
}
