//! Planner / executor / independent evaluator collaboration template (0.37.0 F12).
//!
//! Offline, no provider key required. Demonstrates:
//! 1. a three-role run with versioned file handoffs and an accepted artifact;
//! 2. a forged success summary rejected by the independent evaluator;
//! 3. single-agent vs three-role comparison on the same task (quality, time,
//!    cost), including an over-budget stop.
//!
//! Run: `cargo run -p langchainrust --features collaboration --example collaboration_template`
//!
//! Handoff files are written under the printed temporary directory and removed
//! on exit. Metrics are simulated scripted outputs, not real-model measurements.

use std::collections::BTreeMap;
use std::error::Error;
use std::sync::{Arc, Mutex};

use langchainrust::collaboration::{
    artifact_digest, AcceptanceCriterion, ArtifactRef, ArtifactSource, Budget, CheckResult,
    CollaborationReport, CollaborationRunner, CollaborationStop, CriterionVerifier, Evaluator,
    EvaluatorInput, ExecutionContext, ExecutionOutcome, Executor, HostConstraints, PlanDraft,
    Planner, PlannerInput, RuleEvaluator, SingleAgent,
};

struct DemoPlanner;

impl Planner for DemoPlanner {
    fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
        let mut draft = PlanDraft::new(input.task.clone());
        draft.acceptance.push(AcceptanceCriterion::new(
            "contains-ok",
            "artifact must contain OK",
        ));
        draft.allowed_tools = vec!["write_file".to_string()];
        draft.budget = Budget::new().with_max_rework(2);
        Ok(draft)
    }
}

struct ScriptedExecutor {
    contents: Mutex<Vec<String>>,
    cost_usd: f64,
    duration_ms: u64,
}

impl ScriptedExecutor {
    fn new(contents: Vec<&str>, cost_usd: f64, duration_ms: u64) -> Self {
        Self {
            contents: Mutex::new(contents.into_iter().map(str::to_string).collect()),
            cost_usd,
            duration_ms,
        }
    }
}

impl Executor for ScriptedExecutor {
    fn execute(&self, context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
        let mut queue = self
            .contents
            .lock()
            .map_err(|_| "executor queue poisoned".to_string())?;
        let content = if queue.is_empty() {
            "bad".to_string()
        } else {
            queue.remove(0)
        };
        let path = format!("artifact-{}.txt", context.revision);
        Ok(
            ExecutionOutcome::new(format!("revision {} produced artifact", context.revision))
                .with_artifact(
                    ArtifactRef::new(format!("a-{}", context.revision), &path)
                        .with_digest(artifact_digest(&content)),
                )
                .with_claimed_success(true)
                .with_cost_usd(self.cost_usd)
                .with_duration_ms(self.duration_ms),
        )
    }
}

struct ContainsOk;

impl CriterionVerifier for ContainsOk {
    fn verify(&self, input: &EvaluatorInput, criterion: &AcceptanceCriterion) -> CheckResult {
        if criterion.id != "contains-ok" {
            return CheckResult {
                criterion_id: criterion.id.clone(),
                passed: true,
                reason: None,
            };
        }
        let passed = input
            .artifacts
            .iter()
            .any(|artifact| artifact.content.contains("OK"));
        CheckResult {
            criterion_id: criterion.id.clone(),
            passed,
            reason: if passed {
                None
            } else {
                Some("no authorized artifact contains OK".to_string())
            },
        }
    }
}

fn rule_evaluator() -> Arc<dyn Evaluator> {
    Arc::new(RuleEvaluator::new("rule-v1", Arc::new(ContainsOk)))
}

struct StaticArtifacts {
    files: BTreeMap<String, String>,
}

impl ArtifactSource for StaticArtifacts {
    fn read(&self, artifact: &ArtifactRef) -> Result<String, String> {
        self.files
            .get(&artifact.path)
            .cloned()
            .ok_or_else(|| format!("artifact path '{}' is not authorized", artifact.path))
    }
}

struct SingleAgentDemo;

impl SingleAgent for SingleAgentDemo {
    fn run(&self, _task: &str, _constraints: &HostConstraints) -> Result<ExecutionOutcome, String> {
        Ok(ExecutionOutcome::new("single agent attempt")
            .with_artifact(
                ArtifactRef::new("single", "single.txt").with_digest(artifact_digest("not good")),
            )
            .with_claimed_success(true)
            .with_cost_usd(0.02)
            .with_tokens(80)
            .with_duration_ms(40))
    }
}

fn print_report(label: &str, report: &CollaborationReport, handoffs: usize) {
    println!(
        "{label}: stop={:?} accepted={} revisions={} handoff_files={} spend(cost={}, known={}) feedback={:?}",
        report.stop,
        report.accepted(),
        report.revisions.len(),
        handoffs,
        report.spend.cost_usd,
        report.spend.cost_known,
        report.feedback
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    println!("Handoff files: {}", dir.path().join("handoffs").display());

    // 1. Three-role run with an accepted artifact.
    let runner = CollaborationRunner::new(
        Arc::new(DemoPlanner),
        Arc::new(ScriptedExecutor::new(vec!["status OK"], 0.01, 10)),
        rule_evaluator(),
        Arc::new(StaticArtifacts {
            files: BTreeMap::from([("artifact-0.txt".to_string(), "status OK".to_string())]),
        }),
        dir.path().join("handoffs"),
    )?;
    let accepted = runner.run("inspect project vA", HostConstraints::new())?;
    assert_eq!(accepted.stop, CollaborationStop::Accepted);
    let handoffs = runner.handoffs().all()?;
    assert_eq!(handoffs.len(), 3);
    print_report("1. accepted", &accepted, handoffs.len());
    for handoff in &handoffs {
        println!(
            "   handoff v{}: {:?} -> {:?} ({})",
            handoff.version, handoff.from, handoff.to, handoff.summary
        );
    }

    // 2. Forged success summary: the executor claims success and writes a
    // summary, but the artifact fails the business criterion. The evaluator
    // rejects it and the runner stops at the rework limit.
    let forged_runner = CollaborationRunner::new(
        Arc::new(DemoPlanner),
        Arc::new(ScriptedExecutor::new(
            vec!["not good", "still bad"],
            0.01,
            10,
        )),
        rule_evaluator(),
        Arc::new(StaticArtifacts {
            files: BTreeMap::from([("artifact-0.txt".to_string(), "not good".to_string())]),
        }),
        dir.path().join("handoffs-forged"),
    )?;
    let constraints = HostConstraints::new().with_budget(Budget::new().with_max_rework(1));
    let forged = forged_runner.run("inspect project vA", constraints)?;
    assert_eq!(forged.stop, CollaborationStop::ReworkLimitExceeded);
    print_report(
        "2. forged summary rejected",
        &forged,
        forged_runner.handoffs().all()?.len(),
    );

    // 3. Single-agent vs three-role comparison on the same task. The single
    // agent fails the same business check; the three-role path passes.
    let comparison_runner = CollaborationRunner::new(
        Arc::new(DemoPlanner),
        Arc::new(ScriptedExecutor::new(vec!["status OK"], 0.01, 10)),
        rule_evaluator(),
        Arc::new(StaticArtifacts {
            files: BTreeMap::from([
                ("artifact-0.txt".to_string(), "status OK".to_string()),
                ("single.txt".to_string(), "not good".to_string()),
            ]),
        }),
        dir.path().join("handoffs-compare"),
    )?;
    let comparison = comparison_runner.compare_with_single(
        &SingleAgentDemo,
        "inspect project vA",
        HostConstraints::new(),
    )?;
    println!(
        "3. comparison single: accepted={} checks={}/{} cost={:?} duration_ms={:?} attempts={}",
        comparison.single.accepted,
        comparison.single.passed_checks,
        comparison.single.required_checks,
        comparison.single.cost_usd,
        comparison.single.duration_ms,
        comparison.single.attempts
    );
    println!(
        "   comparison three_role: accepted={} checks={}/{} cost={:?} duration_ms={:?} attempts={}",
        comparison.three_role.accepted,
        comparison.three_role.passed_checks,
        comparison.three_role.required_checks,
        comparison.three_role.cost_usd,
        comparison.three_role.duration_ms,
        comparison.three_role.attempts
    );
    assert!(comparison.three_role.accepted);
    assert!(!comparison.single.accepted);

    // 4. Budget exhaustion stops and returns control to the host.
    let budget_runner = CollaborationRunner::new(
        Arc::new(DemoPlanner),
        Arc::new(ScriptedExecutor::new(vec!["bad", "bad", "bad"], 0.12, 10)),
        rule_evaluator(),
        Arc::new(StaticArtifacts {
            files: BTreeMap::from([("artifact-0.txt".to_string(), "bad".to_string())]),
        }),
        dir.path().join("handoffs-budget"),
    )?;
    let budget_constraints =
        HostConstraints::new().with_budget(Budget::new().with_max_cost_usd(0.1).with_max_rework(5));
    let budget_report = budget_runner.run("inspect project vA", budget_constraints)?;
    assert_eq!(budget_report.stop, CollaborationStop::BudgetExhausted);
    print_report(
        "4. budget exhausted",
        &budget_report,
        budget_runner.handoffs().all()?.len(),
    );

    println!("Collaboration template demo complete (simulated metrics).");
    Ok(())
}
