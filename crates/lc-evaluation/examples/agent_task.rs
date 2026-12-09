//! Offline Agent task evaluation: answer, tool, source and assertion checks,
//! then a baseline-vs-candidate comparison by stable `case_id`.
//!
//! Run with:
//! `cargo run -p lc-evaluation --example agent_task`

use std::error::Error;

use lc_evaluation::{
    compare_agent_reports, AgentAssertion, AgentRunResult, AgentTask, AgentTaskDataset,
    AgentTaskRunner, AgentToolEvent, AgentToolStatus, ScriptedAgent, TokenUsage, ToolExpectation,
};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let dataset = AgentTaskDataset::new(vec![
        AgentTask::new("case-1", "2+2?")
            .with_expected_answer("4")
            .with_assertion(AgentAssertion::Contains {
                text: "4".to_string(),
            })
            .with_expected_tool(
                ToolExpectation::new("calculator").with_argument("expression", json!("2+2")),
            )
            .with_expected_source("doc-1"),
        AgentTask::new("case-2", "What is the refund window?")
            .with_assertion(AgentAssertion::Contains {
                text: "30 days".to_string(),
            })
            .with_expected_source("doc-2"),
    ])
    .with_dataset_version("demo-v1")
    .with_environment("scripted-agent");

    let mut baseline = ScriptedAgent::new();
    baseline.insert(
        "case-1",
        AgentRunResult::completed("4")
            .with_tool_events(vec![AgentToolEvent::new(
                "call-1",
                "calculator",
                json!({"expression": "2+2"}),
                AgentToolStatus::Ok,
            )
            .with_result("4")])
            .with_sources(vec!["doc-1".to_string()])
            .with_duration_ms(12)
            .with_token_usage(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 2,
                model: Some("scripted".to_string()),
            })
            .with_cost_usd(0.001),
    );
    // Right answer, but no source: this must not pass.
    baseline.insert(
        "case-2",
        AgentRunResult::completed("30 days").with_sources(Vec::new()),
    );

    let mut candidate = ScriptedAgent::new();
    candidate.insert(
        "case-1",
        AgentRunResult::completed("4")
            .with_tool_events(vec![AgentToolEvent::new(
                "call-1",
                "calculator",
                json!({"expression": "2+2"}),
                AgentToolStatus::Ok,
            )
            .with_result("4")])
            .with_sources(vec!["doc-1".to_string()])
            .with_duration_ms(10)
            .with_token_usage(TokenUsage {
                prompt_tokens: 8,
                completion_tokens: 2,
                model: Some("scripted".to_string()),
            })
            .with_cost_usd(0.0008),
    );
    candidate.insert(
        "case-2",
        AgentRunResult::completed("30 days").with_sources(vec!["doc-2".to_string()]),
    );

    let baseline_report = AgentTaskRunner::new()
        .with_run_id("baseline")
        .run(&dataset, &baseline)
        .await?;
    let candidate_report = AgentTaskRunner::new()
        .with_run_id("candidate")
        .run(&dataset, &candidate)
        .await?;

    println!("baseline summary: {:?}", baseline_report.summary);
    println!("candidate summary: {:?}", candidate_report.summary);
    println!("baseline failures: {:?}", baseline_report.failures);

    let comparison = compare_agent_reports(&baseline_report, &candidate_report);
    println!("comparable: {}", comparison.comparable);
    println!("comparison summary: {:?}", comparison.summary);
    for delta in &comparison.per_case {
        println!(
            "{}: baseline={:?} candidate={:?} change={:?}",
            delta.case_id, delta.baseline_passed, delta.candidate_passed, delta.change
        );
    }

    println!("{}", candidate_report.to_json_pretty()?);
    Ok(())
}
