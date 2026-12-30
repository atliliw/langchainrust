//! AG-UI projection for an authorized journal subscription.
use lc_agents::durable::{RunEvent, RunEventKind};
use serde_json::{json, Value};

// Emit one frame per journal coordinate so reconnect cannot cut an event in half.
pub(super) fn project(event: &RunEvent) -> Option<Value> {
    let run = &event.run_id;
    let timestamp = event.at_ms;
    Some(match &event.event {
        RunEventKind::RunStarted { .. } => {
            json!({"type":"RUN_STARTED","threadId":run,"runId":run,"timestamp":timestamp})
        }
        RunEventKind::RunFinished { output, .. } => {
            json!({"type":"RUN_FINISHED","threadId":run,"runId":run,"result":output,"timestamp":timestamp})
        }
        RunEventKind::RunFailed { .. } => {
            json!({"type":"RUN_ERROR","message":"Run failed","code":"RUN_FAILED","timestamp":timestamp})
        }
        RunEventKind::RunCancelled { .. } => {
            json!({"type":"RUN_ERROR","message":"Run cancelled","code":"RUN_CANCELLED","timestamp":timestamp})
        }
        RunEventKind::RunPaused { .. } => custom("lc.run.paused", timestamp, json!({"runId":run})),
        RunEventKind::RunResumed { .. } => {
            custom("lc.run.resumed", timestamp, json!({"runId":run}))
        }
        RunEventKind::ToolStarted {
            tool, tool_call_id, ..
        } => custom(
            "lc.tool.started",
            timestamp,
            json!({"tool":tool,"callId":tool_call_id}),
        ),
        RunEventKind::ToolFinished {
            tool,
            tool_call_id,
            outcome,
            ..
        } => custom(
            "lc.tool.finished",
            timestamp,
            json!({"tool":tool,"callId":tool_call_id,"outcome":outcome}),
        ),
        RunEventKind::ApprovalRequested { tool, tool_call_id } => custom(
            "lc.approval.requested",
            timestamp,
            json!({"tool":tool,"callId":tool_call_id}),
        ),
        RunEventKind::ApprovalDecided {
            tool_call_id,
            approved,
            ..
        } => custom(
            "lc.approval.decided",
            timestamp,
            json!({"callId":tool_call_id,"approved":approved}),
        ),
        RunEventKind::Custom { name, payload }
            if matches!(
                name.as_str(),
                "managed_control" | "managed_control_observed"
            ) =>
        {
            custom(
                "lc.control",
                timestamp,
                json!({"event":name,"version":payload.get("version").and_then(Value::as_u64)}),
            )
        }
        _ => return None,
    })
}

fn custom(name: &str, timestamp: u64, value: Value) -> Value {
    json!({"type":"CUSTOM","name":name,"value":value,"timestamp":timestamp})
}
