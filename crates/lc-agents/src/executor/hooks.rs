// lc-agents/src/executor/hooks.rs
//! Completion hooks run around each LLM call (rate limiting / quota).

use super::AgentError;
use crate::hooks::{
    AgentHook, CompletionAction, CompletionContext, CompletionId, CompletionResult,
};
use crate::types::AgentOutput;
use lc_core::language_models::TokenUsage;
use lc_schema::Message;
use std::collections::HashMap;
use std::sync::Arc;

/// P2-9: run completion hooks before each LLM call (rate limiting / quota).
///
/// Builds a [`CompletionContext`] then calls `on_before_completion` on each hook:
/// - `Continue` → allow;
/// - `Modify` → the executor cannot rewrite the Agent's own prompt, so it logs a warn
///   and continues;
/// - `Reject { reason }` → converted into an `AgentError` that aborts this round.
pub(crate) fn run_before_completion_hooks(
    hooks: &[Arc<dyn AgentHook>],
    inputs: &HashMap<String, String>,
) -> Result<CompletionId, AgentError> {
    let input = inputs.get("input");
    let messages = inputs
        .iter()
        .filter(|(key, value)| {
            // `experience` mirrors the block already prepended to `input`.
            // Counting both would double the estimate for built-in agents.
            !(key.as_str() == super::experience_planner::EXPERIENCE_INPUT_KEY
                && input.is_some_and(|input| input.contains(value.as_str())))
        })
        .map(|(_, value)| Message::human(value.clone()))
        .collect::<Vec<_>>();
    let request_id = CompletionId::next();
    let mut ctx = CompletionContext {
        request_id,
        messages,
        model: "agent".to_string(),
        metadata: HashMap::new(),
    };
    for hook in hooks {
        match hook.on_before_completion(&mut ctx) {
            CompletionAction::Continue => {}
            CompletionAction::Modify { .. } => {
                log::warn!(
                    target: "lc_agents::security",
                    "CompletionAction::Modify ignored at AgentExecutor level (agent builds its own prompt)"
                );
            }
            CompletionAction::Reject { reason } => {
                // Hooks earlier in the chain may already have reserved budget
                // for THIS request; release only this request's reservation.
                cancel_completion_hooks(hooks, request_id);
                return Err(AgentError::Other(format!(
                    "LLM call rejected by hook: {reason}"
                )));
            }
        }
    }
    Ok(request_id)
}

/// Releases reservations made by hooks for a completion that will not run.
pub(crate) fn cancel_completion_hooks(hooks: &[Arc<dyn AgentHook>], request_id: CompletionId) {
    for hook in hooks {
        hook.on_completion_cancelled(request_id);
    }
}

/// P2-9: run completion hooks after each LLM call (accumulate token usage).
///
/// Builds a [`CompletionResult`] then calls `on_after_completion` on each hook; a hook
/// error only logs a warn and does not abort execution (same tolerance policy as
/// `on_after_tool_call`).
pub(crate) fn run_after_completion_hooks(
    hooks: &[Arc<dyn AgentHook>],
    request_id: CompletionId,
    output: &AgentOutput,
    token_usage: Option<&TokenUsage>,
) {
    let message = Message::ai(match output {
        AgentOutput::Finish(finish) => finish.output().unwrap_or("").to_string(),
        _ => String::new(),
    });
    let mut ctx = CompletionResult {
        request_id,
        message,
        tokens_used: token_usage.cloned(),
    };
    for hook in hooks {
        if let Err(e) = hook.on_after_completion(&mut ctx) {
            log::warn!("Hook on_after_completion error: {}", e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::CompletionAction;
    use std::sync::Mutex;

    struct CapturingMessages(Mutex<Vec<String>>);

    impl AgentHook for CapturingMessages {
        fn on_before_completion(&self, ctx: &mut CompletionContext) -> CompletionAction {
            self.0
                .lock()
                .unwrap()
                .extend(ctx.messages.iter().map(|message| message.content.clone()));
            CompletionAction::Continue
        }
    }

    #[test]
    fn experience_mirror_is_not_counted_twice_in_the_budget_context() {
        let block = "<experience_context>rule</experience_context>";
        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), format!("{block}\nactual task"));
        inputs.insert(
            super::super::experience_planner::EXPERIENCE_INPUT_KEY.to_string(),
            block.to_string(),
        );
        let hook = Arc::new(CapturingMessages(Mutex::new(Vec::new())));
        let hooks: Vec<Arc<dyn AgentHook>> = vec![hook.clone()];
        run_before_completion_hooks(&hooks, &inputs).unwrap();
        let captured = hook.0.lock().unwrap();
        assert_eq!(
            captured.len(),
            1,
            "the mirrored experience field must not add a second message"
        );
        assert_eq!(captured[0], format!("{block}\nactual task"));
    }
}
