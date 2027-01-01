// src/agents/function_calling/agent.rs
//! Function Calling Agent implementation
//!
//! An agent that uses the LLM's native Function Calling, without text parsing.
//! Supports any LLM provider that implements `BaseChatModel`.

use crate::executor::{delimited_memory_block, SEMANTIC_MEMORY_INPUT_KEY};
use crate::{AgentAction, AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent, ToolInput};
use async_trait::async_trait;
use futures_util::StreamExt;
use lc_core::language_models::{BaseChatModel, LLMResult, TokenUsage};
use lc_core::runnables::RunnableConfig;
use lc_core::tools::{to_tool_definition, BaseTool, ToolCall, ToolDefinition};
use lc_providers::ProviderError;
use lc_schema::Message;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Combines the usage of the original reply and its JSON-repair round.
fn combine_usage(first: Option<TokenUsage>, second: Option<TokenUsage>) -> Option<TokenUsage> {
    lc_core::observability::measurement::additional_attempt(first.as_ref(), second.as_ref());
    match (first, second) {
        (None, None) => None,
        (Some(usage), None) | (None, Some(usage)) => Some(usage),
        (Some(mut first), Some(second)) => {
            first.prompt_tokens = first.prompt_tokens.saturating_add(second.prompt_tokens);
            first.completion_tokens = first
                .completion_tokens
                .saturating_add(second.completion_tokens);
            first.total_tokens = first.total_tokens.saturating_add(second.total_tokens);
            first.cache_read_tokens = first
                .cache_read_tokens
                .saturating_add(second.cache_read_tokens);
            first.cache_creation_tokens = first
                .cache_creation_tokens
                .saturating_add(second.cache_creation_tokens);
            Some(first)
        }
    }
}

/// How the agent asks the model to call tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolCallingMode {
    /// Use provider-native `tool_calls` (default).
    #[default]
    Native,
    /// Embed the tool schemas in the prompt and parse a JSON tool protocol.
    /// For models without native tool calling.
    Json,
}

/// Function Calling Agent
///
/// An agent that uses the LLM's native Function Calling.
/// Does not rely on text parsing; handles `tool_calls` directly.
/// Supports any LLM provider that implements `BaseChatModel`.
pub struct FunctionCallingAgent {
    /// LLM client (with tools bound)
    llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,

    /// Original handle for switching protocols without leaking native bindings.
    source_llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,

    /// Available tools
    tools: Vec<Arc<dyn BaseTool>>,

    /// Custom system prompt
    system_prompt: Option<String>,

    /// Token usage from the most recent `plan()` call (P1-5).
    ///
    /// A reader–writer lock (锁细化): written once per `plan()` in async context
    /// and read (as a snapshot) many times, so concurrent readers don't
    /// serialize on a `Mutex`. The guard is never held across an `await`, so the
    /// async `plan` future stays `Send` even when the lock is taken.
    last_token_usage: std::sync::RwLock<Option<TokenUsage>>,

    /// Iteration cap surfaced to `AgentExecutor` via [`BaseAgent::max_iterations`]
    /// (§8.2.2 fix: `AgentBuilder::max_iterations` was a silent no-op). Defaults
    /// to 10, matching the executor default; the executor's own
    /// `with_max_iterations` override still wins because it is applied after
    /// this value is read during construction.
    max_iterations: usize,

    /// How tool calls are requested from the model.
    tool_mode: ToolCallingMode,
}

// Match the executor's first-registration-wins dispatch for both wire protocols.
fn declared_tools(tools: &[Arc<dyn BaseTool>]) -> impl Iterator<Item = &Arc<dyn BaseTool>> {
    let mut seen = std::collections::HashSet::new();
    tools.iter().filter(move |&tool| seen.insert(tool.name()))
}

fn declarations(tools: &[Arc<dyn BaseTool>]) -> Vec<ToolDefinition> {
    declared_tools(tools)
        .map(|tool| to_tool_definition(tool.as_ref()))
        .collect()
}

impl FunctionCallingAgent {
    async fn plan_with_usage(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        config: Option<&RunnableConfig>,
    ) -> (Result<AgentOutput, AgentError>, Option<TokenUsage>) {
        let messages = match self.build_messages(inputs, intermediate_steps) {
            Ok(messages) => messages,
            Err(error) => return (Err(error), None),
        };

        // A18: forward the executor's config so the provider dispatches the
        // planning-round `on_llm_*` callbacks.
        let result: LLMResult = match crate::retry::retry_chat(
            self.llm.as_ref(),
            messages.clone(),
            config.cloned(),
            &crate::retry::RetryConfig::default(),
        )
        .await
        {
            Ok(result) => result,
            Err(error) => {
                return (
                    Err(AgentError::Other(format!("LLM call failed: {}", error))),
                    None,
                )
            }
        };

        // The usage belongs to this call; keep the shared field for callers of
        // `last_token_usage`, but return the value directly to the executor so
        // concurrent invocations cannot read each other's numbers.
        let usage = result.token_usage.clone();
        if let Ok(mut guard) = self.last_token_usage.write() {
            *guard = usage.clone();
        }

        if let Some(tool_calls) = &result.tool_calls {
            if !tool_calls.is_empty() {
                return (Ok(Self::output_from_tool_calls(tool_calls)), usage);
            }
        }

        if self.tool_mode == ToolCallingMode::Json {
            return self
                .parse_json_with_repair(&messages, &result.content, config, usage)
                .await;
        }

        (
            Ok(AgentOutput::Finish(AgentFinish::new(
                result.content.clone(),
                String::new(),
            ))),
            usage,
        )
    }

    async fn plan_stream_with_usage(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        on_token: &mut (dyn FnMut(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send),
        config: Option<&RunnableConfig>,
    ) -> (Result<AgentOutput, AgentError>, Option<TokenUsage>) {
        // JSON mode buffers the protocol reply: only a final answer is emitted,
        // so protocol JSON never reaches the caller's token stream.
        if self.tool_mode == ToolCallingMode::Json {
            let (output, usage) = self
                .plan_with_usage(intermediate_steps, inputs, config)
                .await;
            let output = match output {
                Ok(output) => output,
                Err(error) => return (Err(error), usage),
            };
            if let AgentOutput::Finish(finish) = &output {
                on_token(finish.output().unwrap_or("").to_string()).await;
            }
            return (Ok(output), usage);
        }

        let messages = match self.build_messages(inputs, intermediate_steps) {
            Ok(messages) => messages,
            Err(error) => return (Err(error), None),
        };

        // A18: stream planning carries the same config as non-streaming plan.
        let mut stream = match self.llm.stream_chat(messages, config.cloned()).await {
            Ok(s) => s,
            Err(e) => {
                log::warn!(
                    "stream_chat unavailable ({}), falling back to non-streaming plan",
                    e
                );
                lc_core::observability::measurement::start_plan();
                let (output, usage) = self
                    .plan_with_usage(intermediate_steps, inputs, config)
                    .await;
                let output = match output {
                    Ok(output) => output,
                    Err(error) => return (Err(error), usage),
                };
                if let AgentOutput::Finish(finish) = &output {
                    on_token(finish.output().unwrap_or("").to_string()).await;
                }
                return (Ok(output), usage);
            }
        };

        // Token by token: forward non-empty text, accumulate the full text + the
        // last non-None usage, and the last non-empty set of complete tool calls
        // (providers attach them to the terminal chunk).
        let mut full = String::new();
        let mut usage: Option<TokenUsage> = None;
        let mut tool_calls: Option<Vec<ToolCall>> = None;
        while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(error) => {
                    return (
                        Err(AgentError::Other(format!("LLM stream error: {}", error))),
                        usage,
                    )
                }
            };
            if !chunk.text.is_empty() {
                on_token(chunk.text.clone()).await;
            }
            full.push_str(&chunk.text);
            if chunk.token_usage.is_some() {
                usage = chunk.token_usage;
            }
            // 0.20.0 S3.2: take the last non-empty tool_calls set so a tool-call
            // step is returned natively below instead of falling back.
            if let Some(tc) = &chunk.tool_calls {
                if !tc.is_empty() {
                    tool_calls = Some(tc.clone());
                }
            }
        }
        if let Ok(mut guard) = self.last_token_usage.write() {
            *guard = usage.clone();
        }

        // 0.20.0 S3.2: tool-call steps stream natively — return the accumulated
        // tool_calls as Action/Actions. Mixed steps keep both: the text already
        // streamed via on_token, the tool calls preserved here.
        if let Some(tc) = &tool_calls {
            return (Ok(Self::output_from_tool_calls(tc)), usage);
        }

        // Neither text nor tool_calls on the stream (a provider without streaming
        // tool-call support on a tool-call step, or an empty reply): fall back to
        // non-streaming plan() so the agent loop does not end early on an empty
        // Finish.
        if full.trim().is_empty() {
            log::debug!(
                "streamed plan produced neither text nor tool_calls, \
                 falling back to non-streaming plan"
            );
            let (output, fallback_usage) = self
                .plan_with_usage(intermediate_steps, inputs, config)
                .await;
            // The streamed call consumed tokens even though it yielded no text;
            // the fallback's usage is additional, not a replacement.
            let combined = combine_usage(usage, fallback_usage);
            let output = match output {
                Ok(output) => output,
                Err(error) => return (Err(error), combined),
            };
            if let AgentOutput::Finish(finish) = &output {
                on_token(finish.output().unwrap_or("").to_string()).await;
            }
            return (Ok(output), combined);
        }

        (
            Ok(AgentOutput::Finish(AgentFinish::new(full, String::new()))),
            usage,
        )
    }

    /// Creates a new Function Calling Agent
    ///
    /// # Parameters
    /// * `llm` - LLM client (any type implementing `BaseChatModel`)
    /// * `tools` - available tools
    /// * `system_prompt` - custom system prompt (optional)
    ///
    /// # Backward compatibility
    /// Legacy code `FunctionCallingAgent::new(openai_chat, tools, None)` still works,
    /// because `OpenAIChat: BaseChatModel` and `OpenAIError: Into<Error>`.
    pub fn new<L>(llm: L, tools: Vec<Arc<dyn BaseTool>>, system_prompt: Option<String>) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self::from_arc(lc_providers::wrap_chat_model(llm), tools, system_prompt)
    }

    /// Create an agent from a model wrapped with lc_providers::wrap_chat_model.
    pub fn from_arc(
        llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
        tools: Vec<Arc<dyn BaseTool>>,
        system_prompt: Option<String>,
    ) -> Self {
        Self::from_arc_with_mode(llm, tools, system_prompt, None)
    }

    pub(crate) fn from_arc_with_mode(
        llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
        tools: Vec<Arc<dyn BaseTool>>,
        system_prompt: Option<String>,
        mode: Option<ToolCallingMode>,
    ) -> Self {
        let mut agent = Self {
            source_llm: llm.clone(),
            llm,
            tools,
            system_prompt,
            last_token_usage: std::sync::RwLock::new(None),
            max_iterations: 10,
            tool_mode: ToolCallingMode::Native,
        };
        agent.configure_protocol(mode);
        agent
    }

    fn configure_protocol(&mut self, mode: Option<ToolCallingMode>) {
        // Some providers treat even an empty tools array as a capability request.
        self.llm = self.source_llm.clone();
        if !self.tools.is_empty() && mode != Some(ToolCallingMode::Json) {
            if let Some(bound) = self.source_llm.bind_tools(self.tool_definitions()) {
                self.llm = Arc::from(bound);
            }
        }
        self.tool_mode = mode.unwrap_or_else(|| {
            if self.llm.uses_json_tool_protocol() {
                ToolCallingMode::Json
            } else {
                ToolCallingMode::Native
            }
        });
    }

    /// Returns the number of registrations, including shadowed duplicates.
    pub fn tools_count(&self) -> usize {
        self.tools.len()
    }

    /// Sets the iteration cap surfaced to the executor through
    /// [`BaseAgent::max_iterations`], clamped to `[1, 100]` (mirrors the
    /// executor and builder clamps so a 0 or runaway limit stays impossible).
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations.clamp(1, 100);
        self
    }

    /// Selects how tools are requested from the model.
    ///
    /// [`ToolCallingMode::Json`] embeds the tool schemas in the prompt and
    /// requires the model to answer with `{"tool":...}` / `{"final":...}`,
    /// which makes tool use work on models without native tool calling.
    pub fn with_tool_mode(mut self, mode: ToolCallingMode) -> Self {
        if self.tool_mode != mode {
            self.configure_protocol(Some(mode));
        }
        self
    }

    /// Returns the system prompt
    pub fn system_prompt(&self) -> Option<&str> {
        self.system_prompt.as_deref()
    }

    fn tool_definitions(&self) -> Vec<ToolDefinition> {
        declarations(&self.tools)
    }

    /// Parses a JSON-mode reply, retrying once with the original reply and the
    /// protocol reminder when it is not valid.
    async fn parse_json_with_repair(
        &self,
        messages: &[Message],
        content: &str,
        config: Option<&RunnableConfig>,
        original_usage: Option<TokenUsage>,
    ) -> (Result<AgentOutput, AgentError>, Option<TokenUsage>) {
        match parse_json_mode_output(content) {
            Ok(output) => (Ok(output), original_usage),
            Err(first_error) => {
                let mut repair = messages.to_vec();
                if !content.is_empty() {
                    repair.push(Message::ai(content));
                }
                repair.push(Message::human(format!(
                    "Your previous reply was not valid for the JSON tool protocol \
                     ({first_error}). Reply with exactly one JSON object and nothing \
                     else: {{\"tool\":\"<name>\",\"input\":{{...}}}} or \
                     {{\"final\":\"<answer>\"}}. No markdown fences."
                )));

                let retried = match crate::retry::retry_chat(
                    self.llm.as_ref(),
                    repair,
                    config.cloned(),
                    &crate::retry::RetryConfig::default(),
                )
                .await
                {
                    Ok(retried) => retried,
                    Err(error) => {
                        return (
                            Err(AgentError::Other(format!(
                                "LLM call failed during JSON repair: {error}"
                            ))),
                            combine_usage(original_usage, None),
                        )
                    }
                };

                let repair_usage = retried.token_usage.clone();
                if let Ok(mut guard) = self.last_token_usage.write() {
                    *guard = repair_usage.clone();
                }

                let parsed = parse_json_mode_output(&retried.content).map_err(|second_error| {
                    AgentError::Other(format!(
                        "JSON tool mode parse failed after one repair: \
                         first={first_error}; second={second_error}"
                    ))
                });
                (parsed, combine_usage(original_usage, repair_usage))
            }
        }
    }

    /// Builds the messages
    fn build_messages(
        &self,
        inputs: &HashMap<String, String>,
        intermediate_steps: &[AgentStep],
    ) -> Result<Vec<Message>, AgentError> {
        let mut messages = Vec::new();

        let mut system_content = self
            .system_prompt
            .clone()
            .unwrap_or_else(|| "你是一个助手，可以使用工具回答问题。".to_string());

        // FA-115: recalled semantic memory must reach the model. Embed it in the
        // system message as a clearly delimited block so it is separate from the
        // user turn and from conversation history (which is added below).
        let memories = inputs
            .get(SEMANTIC_MEMORY_INPUT_KEY)
            .filter(|block| !block.is_empty());
        if let Some(memories) = memories {
            system_content.push_str("\n\n");
            system_content.push_str(&delimited_memory_block(memories));
        }

        messages.push(Message::system(&system_content));

        let default_input = String::new();
        let input = inputs.get("input").unwrap_or(&default_input);
        if let Some(history) = inputs.get(crate::executor::CHAT_MESSAGES_KEY) {
            // This value is produced by AgentExecutor from a Vec<Message>.
            let mut history: Vec<Message> = serde_json::from_str(history)
                .map_err(|e| AgentError::Other(format!("invalid chat messages: {e}")))?;
            // Session messages predate the current round's references.
            if let Some(block) = inputs.get(crate::executor::EXPERIENCE_INPUT_KEY) {
                if let Some(last) = history
                    .iter_mut()
                    .rev()
                    .find(|m| m.message_type == lc_schema::MessageType::Human)
                {
                    last.content = format!("{block}\n{}", last.content);
                }
            }
            messages.extend(history);
        } else {
            messages.push(Message::human(input));
        }

        if self.tool_mode == ToolCallingMode::Json {
            let tools_json =
                serde_json::to_value(self.tool_definitions()).unwrap_or(serde_json::Value::Null);
            messages[0] = Message::system(format!(
                "{system_content}\n\nYou can use these tools (JSON schema):\n{tools_json}\n\n\
                 Reply with exactly one JSON object and nothing else.\n\
                 To call one tool: {{\"tool\":\"<name>\",\"input\":<json matching its parameters>}}\n\
                 To call several tools in one round: \
                 {{\"tool_calls\":[{{\"tool\":\"<name>\",\"input\":<...>}}, ...]}}\n\
                 To finish: {{\"final\":\"<answer>\"}}\n\
                 Do not use markdown fences."
            ));
            for step in intermediate_steps {
                messages.push(Message::ai(action_to_json(&step.action)));
                messages.push(Message::human(format!("Observation: {}", step.observation)));
            }
            return Ok(messages);
        }

        for step in intermediate_steps {
            // B5: pair the ai-side ToolCall id with the tool-result call_id. Uses the
            // action's explicit `tool_call_id` when present; otherwise derives a stable
            // per-action id so the pair stays linked across rebuilds.
            let id = resolve_tool_call_id(&step.action);
            let tool_call = ToolCall::builder(&id)
                .name(&step.action.tool)
                .arguments(match &step.action.tool_input {
                    ToolInput::String { value: s } => s.clone(),
                    ToolInput::Object { value: v } => {
                        serde_json::to_string(v).unwrap_or_else(|_| v.to_string())
                    }
                })
                .build();
            messages.push(Message::ai_with_tool_calls("", vec![tool_call]));
            messages.push(Message::tool(&id, &step.observation));
        }

        Ok(messages)
    }

    /// Converts complete [`ToolCall`]s from an LLM response into an [`AgentOutput`].
    ///
    /// Shared by the non-streaming [`BaseAgent::plan`] and the streaming
    /// [`BaseAgent::plan_stream`]: both receive the same native `tool_calls`
    /// shape, so they build actions identically. 0.20.0 S3.2: `plan_stream`
    /// now reaches this through the streamed chunks instead of a non-streaming
    /// fallback.
    fn output_from_tool_calls(tool_calls: &[ToolCall]) -> AgentOutput {
        let actions: Vec<AgentAction> = tool_calls
            .iter()
            .map(|call| {
                let tool_input =
                    match serde_json::from_str::<serde_json::Value>(&call.function.arguments) {
                        Ok(v) => ToolInput::Object { value: v },
                        Err(_) => ToolInput::String {
                            value: call.function.arguments.clone(),
                        },
                    };

                AgentAction {
                    tool: call.function.name.clone(),
                    tool_input,
                    log: String::new(),
                    // B5: carry the provider tool-call id on the action instead of
                    // stuffing it into `log`, so rebuilders can pair the ToolCall with
                    // its tool result by real id and the executor can stamp it into
                    // observability without guessing.
                    tool_call_id: Some(call.id.clone()),
                    // 0.26.0 M7: propagate the server-executed marker so the
                    // executor re-uses the embedded result instead of re-running
                    // (or not-finding) the server-side tool locally.
                    server_executed: call.server_executed,
                }
            })
            .collect();

        if actions.len() == 1 {
            AgentOutput::Action(actions.into_iter().next().expect("checked len == 1"))
        } else {
            AgentOutput::Actions(actions)
        }
    }
}

/// B5: resolves the id used to pair a `ToolCall` (ai message) with its `tool` result.
///
/// Returns the action's explicit `tool_call_id` when present and non-empty; otherwise
/// derives a deterministic id from `(tool, input)` so the pair stays linked across
/// message rebuilds even for agents that carry no native id.
/// Extracts the first JSON object from a reply, tolerating markdown fences and
/// surrounding prose.
fn extract_json_value(content: &str) -> Option<serde_json::Value> {
    let trimmed = content.trim();
    if let Ok(value) = serde_json::from_str(trimmed) {
        return Some(value);
    }
    let start = content.find('{')?;
    let end = content.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str(&content[start..=end]).ok()
}

/// Parses the JSON tool protocol: `{"tool":...}`, `{"final":...}`, or a
/// `{"tool_calls":[...]}` array.
fn parse_json_mode_output(content: &str) -> Result<AgentOutput, String> {
    let value = extract_json_value(content)
        .ok_or_else(|| format!("no JSON object found in reply: {}", content.trim()))?;
    action_from_json(&value)
}

fn action_from_json(value: &serde_json::Value) -> Result<AgentOutput, String> {
    if let Some(final_text) = value.get("final") {
        let text = match final_text {
            serde_json::Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        return Ok(AgentOutput::Finish(AgentFinish::new(text, String::new())));
    }

    if let Some(tool) = value.get("tool") {
        let name = tool
            .as_str()
            .ok_or_else(|| format!("'tool' must be a string, got {tool}"))?;
        return Ok(AgentOutput::Action(json_action(
            name,
            value
                .get("input")
                .cloned()
                .unwrap_or(serde_json::Value::Null),
        )));
    }

    if let Some(calls) = value.get("tool_calls").and_then(|v| v.as_array()) {
        let actions: Vec<AgentAction> = calls
            .iter()
            .map(|call| {
                let (name, arguments) = match call.get("function") {
                    Some(function) => (
                        function.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                        function.get("arguments").cloned(),
                    ),
                    None => (
                        call.get("name")
                            .or_else(|| call.get("tool"))
                            .and_then(|v| v.as_str())
                            .unwrap_or(""),
                        call.get("input").or_else(|| call.get("arguments")).cloned(),
                    ),
                };
                json_action(name, arguments.unwrap_or(serde_json::Value::Null))
            })
            .filter(|action| !action.tool.is_empty())
            .collect();

        return match actions.len() {
            0 => Err("'tool_calls' was empty or had no named call".to_string()),
            1 => Ok(AgentOutput::Action(actions.into_iter().next().unwrap())),
            _ => Ok(AgentOutput::Actions(actions)),
        };
    }

    Err(format!(
        "JSON object has neither 'tool', 'final', nor 'tool_calls': {value}"
    ))
}

fn json_action(name: &str, input: serde_json::Value) -> AgentAction {
    let tool_input = match input {
        serde_json::Value::String(value) => ToolInput::String { value },
        other => ToolInput::Object { value: other },
    };
    AgentAction {
        tool: name.to_string(),
        tool_input,
        log: String::new(),
        tool_call_id: None,
        server_executed: false,
    }
}

/// Serializes an executed action back into the JSON tool protocol so the model
/// sees its own prior tool call in the same shape it emitted.
fn action_to_json(action: &AgentAction) -> String {
    let input = match &action.tool_input {
        ToolInput::Object { value } => value.clone(),
        ToolInput::String { value } => serde_json::Value::String(value.clone()),
    };
    serde_json::json!({ "tool": action.tool, "input": input }).to_string()
}

fn resolve_tool_call_id(action: &AgentAction) -> String {
    if let Some(id) = &action.tool_call_id {
        if !id.is_empty() {
            return id.clone();
        }
    }
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    action.tool.hash(&mut hasher);
    let input_repr = match &action.tool_input {
        ToolInput::String { value: s } => serde_json::to_string(s).unwrap_or_default(),
        ToolInput::Object { value: v } => serde_json::to_string(v).unwrap_or_default(),
    };
    input_repr.hash(&mut hasher);
    format!("call_{:016x}", hasher.finish())
}

#[async_trait]
impl BaseAgent for FunctionCallingAgent {
    fn validate_cost_budget(
        &self,
        tracker: &Arc<lc_core::cost::CostTracker>,
    ) -> Result<(), AgentError> {
        let model = self.llm.model_name();
        let (model_tracker, provider) = self.llm.cost_tracking().ok_or_else(|| AgentError::Other(format!("model '{model}' requires TokenTrackingLLM with the executor's CostTracker for a USD budget")))?;
        if !Arc::ptr_eq(tracker, &model_tracker) {
            return Err(AgentError::Other(format!(
                "model '{model}' and executor must share the same CostTracker"
            )));
        }
        if tracker.pricing().get(provider.as_deref(), model).is_none() {
            return Err(AgentError::Other(format!("model '{model}' has no price; configure PricingTable::with_model_only or a provider-qualified price before enabling a USD budget")));
        }
        Ok(())
    }

    fn supports_chat_messages(&self) -> bool {
        true
    }

    fn validate_chat_messages(&self, messages: &[Message]) -> Result<(), AgentError> {
        if self.tool_mode == ToolCallingMode::Json {
            for (index, message) in messages.iter().enumerate() {
                if matches!(message.message_type, lc_schema::MessageType::Tool { .. })
                    || message.tool_calls.is_some()
                {
                    return Err(AgentError::Other(format!(
                        "messages[{index}]: native tool calls are unsupported in JSON tool mode"
                    )));
                }
            }
        }
        Ok(())
    }

    /// §8.2.2: surface the agent's configured cap so `AgentExecutor::new` can
    /// pick it up when the caller never overrides the executor default.
    fn max_iterations(&self) -> Option<usize> {
        Some(self.max_iterations)
    }

    async fn plan(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        self.plan_with_usage(intermediate_steps, inputs, config)
            .await
            .0
    }

    async fn plan_measured(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        config: Option<&RunnableConfig>,
    ) -> (Result<AgentOutput, AgentError>, Option<TokenUsage>) {
        self.plan_with_usage(intermediate_steps, inputs, config)
            .await
    }

    /// Streaming plan (S2 + 0.20.0 S3.2): goes through `stream_chat`, forwarding
    /// model text token by token and accumulating usage **and tool calls**.
    ///
    /// The function-calling agent's **final answer** streams out as text token by
    /// token (typewriter effect). **Tool-call steps** now stream natively too:
    /// providers that support streaming `tool_calls` (OpenAI / Azure and their
    /// delegates) attach the complete tool calls to the terminal `StreamChunk`
    /// (`StreamChunk.tool_calls`), which `plan_stream` accumulates and converts
    /// into [`AgentOutput::Action`]/[`AgentOutput::Actions`] — no non-streaming
    /// fallback needed, so the agent loop does not emit a fake "empty Finish".
    /// **Mixed steps** (text + tool calls) keep both: the text already streamed
    /// via `on_token`, the tool calls preserved here.
    ///
    /// The non-streaming [`BaseAgent::plan`] fallback remains only as a safety net
    /// for: `stream_chat` failing immediately, or a provider that yields neither
    /// text nor `tool_calls` on the stream (e.g. one without streaming tool-call
    /// support when the model makes a tool call).
    async fn plan_stream(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        on_token: &mut (dyn FnMut(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send),
        config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        self.plan_stream_with_usage(intermediate_steps, inputs, on_token, config)
            .await
            .0
    }

    async fn plan_stream_measured(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        on_token: &mut (dyn FnMut(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send),
        config: Option<&RunnableConfig>,
    ) -> (Result<AgentOutput, AgentError>, Option<TokenUsage>) {
        self.plan_stream_with_usage(intermediate_steps, inputs, on_token, config)
            .await
    }

    fn get_allowed_tools(&self) -> Option<Vec<&str>> {
        Some(declared_tools(&self.tools).map(|t| t.name()).collect())
    }

    /// Reports the token usage from the most recent `plan()` call (P1-5).
    fn last_token_usage(&self) -> Option<TokenUsage> {
        self.last_token_usage.read().ok().and_then(|g| g.clone())
    }
}

impl std::fmt::Debug for FunctionCallingAgent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FunctionCallingAgent")
            .field("tools_count", &self.tools.len())
            .field("system_prompt", &self.system_prompt)
            .field(
                "has_token_usage",
                &self.last_token_usage.read().ok().is_some(),
            )
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::Stream;
    use lc_core::language_models::{BaseLanguageModel, StreamChunk};
    use lc_core::runnables::{Runnable, RunnableConfig};
    use lc_providers::{AssistantError, OpenAIChat, OpenAIConfig};
    use lc_tools::Calculator;
    use std::sync::Mutex;

    fn create_test_config() -> OpenAIConfig {
        OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1")
    }

    #[test]
    fn test_function_calling_agent_creation() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];

        let agent = FunctionCallingAgent::new(llm, tools, None);
        assert_eq!(agent.tools.len(), 1);
    }

    #[test]
    fn api_dx_duplicate_declarations_match_first_dispatch() {
        struct Named(&'static str, &'static str);
        #[async_trait::async_trait]
        impl BaseTool for Named {
            fn name(&self) -> &str {
                self.0
            }
            fn description(&self) -> &str {
                self.1
            }
            async fn run(&self, _: String) -> Result<String, lc_core::tools::ToolError> {
                Ok(self.1.into())
            }
        }
        let builder = || {
            crate::AgentBuilder::new()
                .llm(OpenAIChat::new(create_test_config()))
                .tool(Named("z", "first"))
                .tool(Named("a", "other"))
                .tool(Named("z", "shadowed"))
        };
        assert!(builder().strict_tools().build_executor().is_err());
        let agent = builder().build().unwrap();
        assert_eq!(agent.tools_count(), 3);
        assert_eq!(agent.get_allowed_tools().unwrap(), vec!["z", "a"]);
        let schemas = agent.tool_definitions();
        assert_eq!(schemas.len(), 2);
        assert_eq!(schemas[0].function.description.as_deref(), Some("first"));
        assert_eq!(schemas[1].function.name, "a");
    }

    #[test]
    fn test_get_allowed_tools() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];

        let agent = FunctionCallingAgent::new(llm, tools, None);

        assert_eq!(agent.tools.len(), 1);
        assert!(agent.system_prompt.is_none());
    }

    #[test]
    fn test_new_with_system_prompt() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];

        let agent = FunctionCallingAgent::new(llm, tools, Some("你是一个数学助手".to_string()));

        assert_eq!(agent.system_prompt, Some("你是一个数学助手".to_string()));
    }

    #[test]
    fn test_build_messages_empty() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];

        let agent = FunctionCallingAgent::new(llm, tools, None);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "计算 2 + 3".to_string());

        let messages = agent.build_messages(&inputs, &[]).unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "你是一个助手，可以使用工具回答问题。");
        assert_eq!(messages[1].content, "计算 2 + 3");
    }

    #[test]
    fn test_build_messages_with_history() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];

        let agent = FunctionCallingAgent::new(llm, tools, None);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "继续计算".to_string());

        let steps = vec![AgentStep::new(
            AgentAction {
                tool: "calculator".to_string(),
                tool_input: ToolInput::String {
                    value: "2 + 3".to_string(),
                },
                log: "call_123".to_string(),
                tool_call_id: Some("call_123".to_string()),
                server_executed: false,
            },
            "5".to_string(),
        )];

        let messages = agent.build_messages(&inputs, &steps).unwrap();

        assert_eq!(messages.len(), 4);
        assert!(messages[2].has_tool_calls());
    }

    /// FA-115: recalled semantic memory reaches the model through the system
    /// message, clearly delimited, without displacing the user turn.
    #[test]
    fn test_build_messages_includes_semantic_memory() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];
        let agent = FunctionCallingAgent::new(llm, tools, None);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "how tall am I".to_string());
        inputs.insert(
            crate::executor::SEMANTIC_MEMORY_INPUT_KEY.to_string(),
            "Relevant memories about the user:\n- prefers metric units".to_string(),
        );

        let messages = agent.build_messages(&inputs, &[]).unwrap();

        assert_eq!(messages.len(), 2);
        assert!(messages[0].content.contains("<remembered_context>"));
        assert!(messages[0].content.contains("</remembered_context>"));
        assert!(messages[0].content.contains("prefers metric units"));
        // The user turn is unchanged: memory lives in the system context only.
        assert_eq!(messages[1].content, "how tall am I");
        assert!(!messages[1].content.contains("prefers metric units"));
    }

    /// FA-115 (JSON tool protocol): the rebuilt system prompt also carries the
    /// recalled memories, so JSON-mode agents do not lose them.
    #[test]
    fn test_build_messages_json_mode_includes_semantic_memory() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let agent =
            FunctionCallingAgent::new(llm, vec![], None).with_tool_mode(ToolCallingMode::Json);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "go".to_string());
        inputs.insert(
            crate::executor::SEMANTIC_MEMORY_INPUT_KEY.to_string(),
            "- the user's team is called Falcon".to_string(),
        );

        let messages = agent.build_messages(&inputs, &[]).unwrap();

        assert!(messages[0].content.contains("<remembered_context>"));
        assert!(messages[0].content.contains("Falcon"));
        assert!(messages[0].content.contains("You can use these tools"));
        assert_eq!(messages[1].content, "go");
    }

    /// B5 (design point 1): the ai-side `ToolCall.id` must pair with the tool-result
    /// `Message::tool` call_id. An explicit `tool_call_id` on the action is reused
    /// verbatim; when the action carries `None`, the same deterministic id is put on
    /// both sides so the pair stays linked across message rebuilds.
    #[test]
    fn tool_call_id_pairs_explicit_and_synthesized() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let agent = FunctionCallingAgent::new(llm, vec![], None);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "go".to_string());

        // 1. Explicit id: both the ToolCall id and the tool-result call_id equal it.
        let steps = vec![AgentStep::new(
            AgentAction {
                tool: "calculator".to_string(),
                tool_input: ToolInput::String {
                    value: "1+1".to_string(),
                },
                log: String::new(),
                tool_call_id: Some("call_explicit".to_string()),
                server_executed: false,
            },
            "2".to_string(),
        )];
        let messages = agent.build_messages(&inputs, &steps).unwrap();
        // [system, human, ai-with-tool-call, tool-result]
        let ai_id = messages[2].get_tool_calls().unwrap()[0].id.clone();
        assert_eq!(
            ai_id, "call_explicit",
            "explicit id must flow to the ToolCall"
        );
        match &messages[3].message_type {
            lc_schema::MessageType::Tool { tool_call_id } => {
                assert_eq!(
                    tool_call_id, &ai_id,
                    "tool-result call_id must equal the ToolCall id"
                );
            }
            other => panic!("expected a Tool message, got {other:?}"),
        }

        // 2. None → non-empty synthesized id, identical on both sides, and
        //    deterministic for the same (tool, input).
        let steps2 = vec![AgentStep::new(
            AgentAction {
                tool: "calculator".to_string(),
                tool_input: ToolInput::String {
                    value: "1+1".to_string(),
                },
                log: String::new(),
                tool_call_id: None,
                server_executed: false,
            },
            "2".to_string(),
        )];
        let m2 = agent.build_messages(&inputs, &steps2).unwrap();
        let tc2_id = m2[2].get_tool_calls().unwrap()[0].id.clone();
        assert!(
            !tc2_id.is_empty() && tc2_id.starts_with("call_"),
            "synth id must be non-empty and namespaced, got {tc2_id}"
        );
        match &m2[3].message_type {
            lc_schema::MessageType::Tool { tool_call_id } => {
                assert_eq!(tool_call_id, &tc2_id, "synthesized ids must pair");
            }
            other => panic!("expected a Tool message, got {other:?}"),
        }
        let m3 = agent.build_messages(&inputs, &steps2).unwrap();
        let tc3_id = m3[2].get_tool_calls().unwrap()[0].id.clone();
        assert_eq!(
            tc2_id, tc3_id,
            "same (tool, input) must yield the same synthesized id"
        );
    }

    #[test]
    fn test_from_arc_creation() {
        let config = create_test_config();
        let llm = OpenAIChat::new(config);
        let llm_arc: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync> =
            lc_providers::wrap_chat_model(llm);
        let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];

        let agent = FunctionCallingAgent::from_arc(llm_arc, tools, Some("test".into()));
        assert_eq!(agent.tools.len(), 1);
        assert_eq!(agent.system_prompt, Some("test".to_string()));
    }

    /// S2 streaming mock: configurable `stream_chat` returns (normal chunks /
    /// immediate failure) and `chat` returns (tool call / final answer), and it
    /// records the call sequence, to verify FunctionCallingAgent's `plan_stream`
    /// override: token-by-token forwarding, empty-stream fallback to
    /// non-streaming plan, and immediate-failure fallback.
    struct MockFuncLLM {
        stream_chunks: Option<Vec<StreamChunk>>,
        chat_result: LLMResult,
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl MockFuncLLM {
        fn new(stream_chunks: Option<Vec<StreamChunk>>, chat_result: LLMResult) -> Self {
            Self {
                stream_chunks,
                chat_result,
                calls: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
    }

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for MockFuncLLM {
        type Error = ProviderError;
        async fn invoke(
            &self,
            input: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.chat(input, config).await
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for MockFuncLLM {
        fn model_name(&self) -> &str {
            "mock-func"
        }
        fn get_num_tokens(&self, t: &str) -> usize {
            t.len()
        }
        fn with_temperature(self, _: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _: usize) -> Self {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for MockFuncLLM {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push("chat".to_string());
            Ok(self.chat_result.clone())
        }
        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            self.calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push("stream_chat".to_string());
            match &self.stream_chunks {
                Some(chunks) => {
                    let items: Vec<Result<StreamChunk, ProviderError>> =
                        chunks.iter().cloned().map(Ok).collect();
                    Ok(Box::pin(futures_util::stream::iter(items)))
                }
                None => Err(ProviderError::Assistant(AssistantError::Api(
                    "stream_chat unavailable".to_string(),
                ))),
            }
        }
    }

    #[tokio::test]
    async fn usd_budget_requires_configured_price_before_normal_and_streaming_calls() {
        use lc_core::cost::{CostTracker, ModelPrice, PricingTable};
        use lc_core::token_counter::{CharRatioCounter, TokenTrackingLLM};
        let budget = crate::executor::BudgetConfig {
            max_cost_usd: Some(100.0),
            ..Default::default()
        };
        for price in [
            None,
            Some(ModelPrice::free()),
            Some(ModelPrice::new(1.0, 1.0)),
        ] {
            let model = MockFuncLLM::new(
                Some(vec![StreamChunk {
                    token_usage: Some(TokenUsage {
                        prompt_tokens: 8,
                        completion_tokens: 6,
                        total_tokens: 14,
                        ..TokenUsage::default()
                    }),
                    ..StreamChunk::new("ok")
                }]),
                text_result("ok"),
            );
            let calls = model.calls.clone();
            let table = match price {
                Some(p) => PricingTable::new().with_model_only("mock-func", p),
                None => PricingTable::new(),
            };
            let tracker = Arc::new(CostTracker::new(Arc::new(table)));
            let tracked = TokenTrackingLLM::new(model, Arc::new(CharRatioCounter::new(4)))
                .with_cost_tracker(tracker.clone());
            let agent = FunctionCallingAgent::new(tracked, vec![], None);
            let executor = crate::AgentExecutor::new(Arc::new(agent), vec![])
                .with_cost_tracker(tracker.clone())
                .with_budget(budget.clone());
            let normal = executor.invoke("hi".into()).await;
            let streamed: Vec<_> = executor.stream("hi".into()).collect().await;
            if price.is_none() {
                assert!(normal.unwrap_err().to_string().contains("mock-func"));
                assert!(streamed.iter().any(Result::is_err));
                assert!(calls.lock().unwrap().is_empty());
            } else {
                normal.unwrap();
                assert!(streamed.iter().all(Result::is_ok));
                assert_eq!(calls.lock().unwrap().len(), 2);
                assert_eq!(tracker.report().await.unpriced_calls, 0);
                if let Some(price) = price {
                    if price.input_per_1k > 0.0 {
                        assert!(tracker.total_cost_usd().await > 0.0);
                    }
                }
            }
        }
    }

    fn calculator_call_result() -> LLMResult {
        let call = ToolCall::builder("call_1")
            .name("calculator")
            .arguments(r#"{"expression": "2+3"}"#)
            .build();
        LLMResult {
            content: String::new(),
            model: "mock-func".to_string(),
            token_usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                ..TokenUsage::default()
            }),
            tool_calls: Some(vec![call]),
            thinking_content: None,
            finish_reason: None,
        }
    }

    fn text_result(content: &str) -> LLMResult {
        LLMResult {
            content: content.to_string(),
            model: "mock-func".to_string(),
            token_usage: Some(TokenUsage {
                prompt_tokens: 8,
                completion_tokens: 6,
                total_tokens: 14,
                ..TokenUsage::default()
            }),
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        }
    }

    fn streaming_agent(llm: MockFuncLLM) -> (FunctionCallingAgent, Arc<MockFuncLLM>) {
        let arc: Arc<MockFuncLLM> = Arc::new(llm);
        let agent = FunctionCallingAgent::from_arc(
            arc.clone() as Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
            vec![],
            None,
        );
        (agent, arc)
    }

    /// S2: the final answer streams out token by token (Text events), and the streaming usage is recorded for the budget gate.
    #[tokio::test]
    async fn test_function_calling_plan_stream_streams_final_answer() {
        let llm = MockFuncLLM::new(
            Some(vec![
                StreamChunk::new("Final "),
                StreamChunk {
                    thinking_content: None,
                    text: "Answer: 42".to_string(),
                    token_usage: Some(TokenUsage {
                        prompt_tokens: 10,
                        completion_tokens: 5,
                        total_tokens: 15,
                        ..TokenUsage::default()
                    }),
                    tool_calls: None,
                    finish_reason: None,
                },
            ]),
            text_result("unused"),
        );
        let (agent, llm) = streaming_agent(llm);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "计算 6 * 7".to_string());
        let mut received = String::new();
        let mut on_token = |text: String| {
            received.push_str(&text);
            Box::pin(async move {}) as Pin<Box<dyn Future<Output = ()> + Send>>
        };

        let output = agent
            .plan_stream(&[], &inputs, &mut on_token, None)
            .await
            .expect("plan_stream should succeed");

        assert_eq!(received, "Final Answer: 42");
        assert!(matches!(
            output,
            AgentOutput::Finish(f) if f.output() == Some("Final Answer: 42")
        ));
        let usage = agent.last_token_usage().expect("streaming usage recorded");
        assert_eq!(usage.total_tokens, 15);
        // Took the streaming path: only stream_chat was called, no chat fallback.
        assert_eq!(llm.calls(), vec!["stream_chat"]);
    }

    /// S2 + 0.20.0 S3.2: a provider **without** streaming tool_calls support
    /// yields only empty text + usage chunks on a tool-call step — `plan_stream`
    /// falls back to non-streaming `plan()` to get the native tool calls, without
    /// a fake "empty Finish" stream. Providers that DO stream tool_calls take the
    /// native path (see `test_..._streams_tool_call_natively`).
    #[tokio::test]
    async fn test_function_calling_plan_stream_falls_back_when_no_streaming_tool_calls() {
        // Simulate a tool-call step: the stream only returns empty text + usage chunks.
        let llm = MockFuncLLM::new(
            Some(vec![StreamChunk {
                thinking_content: None,
                text: String::new(),
                token_usage: Some(TokenUsage {
                    prompt_tokens: 5,
                    completion_tokens: 0,
                    total_tokens: 5,
                    ..TokenUsage::default()
                }),
                tool_calls: None,
                finish_reason: None,
            }]),
            calculator_call_result(),
        );
        let (agent, llm) = streaming_agent(llm);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "计算 2 + 3".to_string());
        let mut emitted: Vec<String> = Vec::new();
        let mut on_token = |text: String| {
            emitted.push(text);
            Box::pin(async move {}) as Pin<Box<dyn Future<Output = ()> + Send>>
        };

        let (output, usage) = agent
            .plan_stream_measured(&[], &inputs, &mut on_token, None)
            .await;
        let output = output.expect("plan_stream should succeed");

        assert!(
            matches!(&output, AgentOutput::Action(a) if a.tool == "calculator"),
            "tool-call step must return Action"
        );
        assert!(emitted.is_empty(), "tool-call step emits no free text");
        // The stream reported 5 tokens and the fallback chat reported 15; both
        // calls were billed, so the returned usage must be their sum.
        let usage = usage.expect("usage must include stream and fallback");
        assert_eq!(usage.total_tokens, 20);
        // Tool-call step: start the stream (empty text) first, then fall back to non-streaming chat for native tool_calls.
        assert_eq!(llm.calls(), vec!["stream_chat", "chat"]);
    }

    /// S2: when `stream_chat` fails immediately, `plan_stream` falls back to
    /// non-streaming `plan()`, forwarding the final answer as a single Text event
    /// (consistent with the old non-streaming path).
    #[tokio::test]
    async fn test_function_calling_plan_stream_falls_back_on_immediate_error() {
        let llm = MockFuncLLM::new(None, text_result("Final Answer: 42"));
        let (agent, llm) = streaming_agent(llm);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "计算 6 * 7".to_string());
        let mut received = String::new();
        let mut on_token = |text: String| {
            received.push_str(&text);
            Box::pin(async move {}) as Pin<Box<dyn Future<Output = ()> + Send>>
        };

        let output = agent
            .plan_stream(&[], &inputs, &mut on_token, None)
            .await
            .expect("fallback plan should succeed");

        assert_eq!(received, "Final Answer: 42");
        assert!(matches!(output, AgentOutput::Finish(_)));
        // stream_chat fails immediately → fall back to non-streaming chat, the whole answer forwarded as a single Text event.
        assert_eq!(llm.calls(), vec!["stream_chat", "chat"]);
    }

    /// 0.20.0 S3.2: a provider WITH streaming tool_calls support lets a pure
    /// tool-call step stream natively — the terminal chunk carries the tool calls,
    /// so `plan_stream` returns Action without a non-streaming fallback (no `chat`
    /// call at all).
    #[tokio::test]
    async fn test_function_calling_plan_stream_streams_tool_call_natively() {
        let tool_chunk = StreamChunk {
            thinking_content: None,
            text: String::new(),
            token_usage: Some(TokenUsage {
                prompt_tokens: 5,
                completion_tokens: 0,
                total_tokens: 5,
                ..TokenUsage::default()
            }),
            tool_calls: Some(vec![ToolCall::builder("call_1")
                .name("calculator")
                .arguments(r#"{"expression": "2+3"}"#)
                .build()]),
            finish_reason: None,
        };
        let llm = MockFuncLLM::new(Some(vec![tool_chunk]), text_result("unused"));
        let (agent, llm) = streaming_agent(llm);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "计算 2 + 3".to_string());
        let mut emitted: Vec<String> = Vec::new();
        let mut on_token = |text: String| {
            emitted.push(text);
            Box::pin(async move {}) as Pin<Box<dyn Future<Output = ()> + Send>>
        };

        let output = agent
            .plan_stream(&[], &inputs, &mut on_token, None)
            .await
            .expect("plan_stream should succeed");

        assert!(
            matches!(&output, AgentOutput::Action(a) if a.tool == "calculator"),
            "tool-call step must return Action natively"
        );
        assert!(emitted.is_empty(), "no free text on a pure tool-call step");
        // Native path: only stream_chat ran — no non-streaming fallback.
        assert_eq!(llm.calls(), vec!["stream_chat"]);
    }

    /// 0.20.0 S3.2: a mixed step (model emits text AND a tool call in one stream)
    /// keeps both — the text streams out token by token via on_token, and the
    /// tool call is returned as an Action (previously the tool call was silently
    /// dropped).
    #[tokio::test]
    async fn test_function_calling_plan_stream_mixed_step_keeps_text_and_tool_call() {
        let llm = MockFuncLLM::new(
            Some(vec![
                StreamChunk::new("Let me compute"),
                StreamChunk {
                    thinking_content: None,
                    text: String::new(),
                    token_usage: Some(TokenUsage {
                        prompt_tokens: 5,
                        completion_tokens: 0,
                        total_tokens: 5,
                        ..TokenUsage::default()
                    }),
                    tool_calls: Some(vec![ToolCall::builder("call_1")
                        .name("calculator")
                        .arguments(r#"{"expression": "2+3"}"#)
                        .build()]),
                    finish_reason: None,
                },
            ]),
            text_result("unused"),
        );
        let (agent, llm) = streaming_agent(llm);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "计算 2 + 3".to_string());
        let mut emitted: Vec<String> = Vec::new();
        let mut on_token = |text: String| {
            emitted.push(text);
            Box::pin(async move {}) as Pin<Box<dyn Future<Output = ()> + Send>>
        };

        let output = agent
            .plan_stream(&[], &inputs, &mut on_token, None)
            .await
            .expect("plan_stream should succeed");

        assert_eq!(emitted, vec!["Let me compute"], "preamble streams out");
        assert!(
            matches!(&output, AgentOutput::Action(a) if a.tool == "calculator"),
            "tool call preserved, not dropped"
        );
        // Native path throughout — no non-streaming fallback.
        assert_eq!(llm.calls(), vec!["stream_chat"]);
    }

    /// Scripted model for JSON mode: returns queued replies, records each
    /// prompt, and counts stream calls (JSON mode must not stream protocol JSON).
    struct ScriptedLLM {
        responses: Mutex<std::collections::VecDeque<LLMResult>>,
        seen: Mutex<Vec<Vec<Message>>>,
        stream_calls: Mutex<usize>,
        bound: Mutex<Vec<usize>>,
    }

    impl ScriptedLLM {
        fn new(responses: Vec<LLMResult>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(responses.into()),
                seen: Mutex::new(Vec::new()),
                stream_calls: Mutex::new(0),
                bound: Mutex::new(vec![]),
            })
        }

        fn seen(&self) -> Vec<Vec<Message>> {
            self.seen.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }

        fn stream_calls(&self) -> usize {
            *self.stream_calls.lock().unwrap_or_else(|e| e.into_inner())
        }
    }

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for ScriptedLLM {
        type Error = ProviderError;
        async fn invoke(
            &self,
            input: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.chat(input, config).await
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for ScriptedLLM {
        fn model_name(&self) -> &str {
            "scripted"
        }
        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn with_temperature(self, _: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _: usize) -> Self {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for ScriptedLLM {
        fn bind_tools(
            &self,
            tools: Vec<ToolDefinition>,
        ) -> Option<Box<dyn BaseChatModel<Error = ProviderError> + Send + Sync>> {
            self.bound.lock().unwrap().push(tools.len());
            None
        }

        async fn chat(
            &self,
            messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.seen
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(messages);
            self.responses
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .ok_or_else(|| ProviderError::Config("no scripted response left".to_string()))
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            *self.stream_calls.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            Err(ProviderError::Assistant(AssistantError::Api(
                "JSON mode must not stream".to_string(),
            )))
        }
    }

    fn json_reply(content: &str) -> LLMResult {
        LLMResult {
            content: content.to_string(),
            model: "scripted".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        }
    }

    #[tokio::test]
    async fn executor_keeps_request_history_and_isolates_requests() {
        let llm = ScriptedLLM::new(vec![json_reply("300 yuan"), json_reply("hello")]);
        let agent = FunctionCallingAgent::from_arc(llm.clone(), vec![], None);
        let executor = crate::AgentExecutor::new(Arc::new(agent), vec![]);
        let history = vec![
            Message::human("The budget is 300 yuan"),
            Message::ai("Understood"),
            Message::human("What was the budget?"),
        ];
        assert_eq!(
            executor.invoke_messages(history.clone()).await.unwrap(),
            "300 yuan"
        );
        executor
            .invoke_messages(vec![Message::human("hello")])
            .await
            .unwrap();
        let seen = llm.seen();
        assert_eq!(&seen[0][1..], history.as_slice());
        assert_eq!(&seen[1][1..], &[Message::human("hello")]);
    }

    #[tokio::test]
    async fn executor_preserves_tool_call_associations() {
        let llm = ScriptedLLM::new(vec![json_reply("done")]);
        let agent = FunctionCallingAgent::from_arc(llm.clone(), vec![], None);
        let executor = crate::AgentExecutor::new(Arc::new(agent), vec![]);
        let history = vec![
            Message::human("calculate"),
            Message::ai_with_tool_calls(
                "",
                vec![ToolCall::builder("call_1")
                    .name("calculator")
                    .arguments("{}")
                    .build()],
            ),
            Message::tool("call_1", "2"),
            Message::human("explain"),
        ];
        executor.invoke_messages(history.clone()).await.unwrap();
        assert_eq!(&llm.seen()[0][1..], history.as_slice());
    }

    struct DelayedStreamModel {
        release: Arc<tokio::sync::Notify>,
        seen: Arc<Mutex<Vec<Message>>>,
    }

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for DelayedStreamModel {
        type Error = ProviderError;
        async fn invoke(
            &self,
            input: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.chat(input, config).await
        }
    }
    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for DelayedStreamModel {
        fn model_name(&self) -> &str {
            "delayed"
        }
        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn with_temperature(self, _: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _: usize) -> Self {
            self
        }
    }
    #[async_trait]
    impl BaseChatModel for DelayedStreamModel {
        async fn chat(
            &self,
            messages: Vec<Message>,
            _: Option<RunnableConfig>,
        ) -> Result<LLMResult, ProviderError> {
            *self.seen.lock().unwrap() = messages;
            Ok(json_reply("first second"))
        }
        async fn stream_chat(
            &self,
            messages: Vec<Message>,
            _: Option<RunnableConfig>,
        ) -> Result<
            Pin<Box<dyn Stream<Item = Result<StreamChunk, ProviderError>> + Send>>,
            ProviderError,
        > {
            *self.seen.lock().unwrap() = messages;
            let release = self.release.clone();
            let first = futures_util::stream::once(async { Ok(StreamChunk::new("first")) });
            let second = futures_util::stream::once(async move {
                release.notified().await;
                Ok(StreamChunk::new(" second"))
            });
            Ok(Box::pin(first.chain(second)))
        }
    }

    #[tokio::test]
    async fn streaming_model_emits_first_chunk_before_release_with_history() {
        let release = Arc::new(tokio::sync::Notify::new());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let model = DelayedStreamModel {
            release: release.clone(),
            seen: seen.clone(),
        };
        let agent = FunctionCallingAgent::new(model, vec![], None);
        let executor = crate::AgentExecutor::new(Arc::new(agent), vec![]);
        let history = vec![
            Message::human("budget 300"),
            Message::ai("noted"),
            Message::human("what budget?"),
        ];
        let mut stream = executor.stream_messages(history.clone()).unwrap();
        let first = tokio::time::timeout(std::time::Duration::from_secs(2), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(matches!(first, crate::AgentStreamEvent::Text { content } if content == "first"));
        assert_eq!(&seen.lock().unwrap()[1..], history.as_slice());
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), stream.next())
                .await
                .is_err()
        );
        release.notify_one();
        let second = stream.next().await.unwrap().unwrap();
        assert!(
            matches!(second, crate::AgentStreamEvent::Text { content } if content == " second")
        );
        assert!(matches!(
            stream.next().await.unwrap().unwrap(),
            crate::AgentStreamEvent::FinalAnswer { .. }
        ));
    }

    fn json_agent(llm: Arc<ScriptedLLM>, tools: Vec<Arc<dyn BaseTool>>) -> FunctionCallingAgent {
        FunctionCallingAgent::from_arc(
            llm as Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
            tools,
            None,
        )
        .with_tool_mode(ToolCallingMode::Json)
    }

    #[tokio::test]
    async fn api_onboarding_builder_uses_only_the_requested_protocol() {
        let llm = ScriptedLLM::new(vec![
            json_reply("plain"),
            json_reply(r#"{"tool":"calculator","input":{"expression":"2+3"}}"#),
            json_reply(r#"{"final":"5"}"#),
        ]);
        let builder = || crate::AgentBuilder::new().llm_from_arc(llm.clone());
        let plain = builder().build_executor().unwrap();
        assert_eq!(plain.invoke("hello".into()).await.unwrap(), "plain");
        let json = builder()
            .tool(Calculator::new())
            .tool_mode(ToolCallingMode::Json)
            .build_executor()
            .unwrap();
        assert_eq!(json.invoke("2+3".into()).await.unwrap(), "5");
        let prompts = llm.seen();
        assert_eq!(prompts.len(), 3);
        assert!(prompts[1][0].content.contains("calculator"));
        assert!(prompts[2].iter().any(|m| m.content.contains("2+3 = 5")));
        assert!(llm.bound.lock().unwrap().is_empty());
        let _native = builder().tool(Calculator::new()).build_executor().unwrap();
        assert_eq!(*llm.bound.lock().unwrap(), vec![1]);
    }

    #[test]
    fn json_mode_prompt_embeds_tool_schema_and_protocol() {
        let llm = ScriptedLLM::new(vec![]);
        let agent = json_agent(llm, vec![Arc::new(Calculator::new())]);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "2 + 3".to_string());
        let messages = agent.build_messages(&inputs, &[]).unwrap();

        let system = &messages[0].content;
        assert!(system.contains("calculator"), "{system}");
        assert!(system.contains("\"tool\""), "{system}");
        assert!(system.contains("\"final\""), "{system}");
        assert!(system.contains("JSON"), "{system}");
    }

    #[test]
    fn json_mode_parser_handles_tool_final_fences_and_arrays() {
        let action = parse_json_mode_output(
            "```json\n{\"tool\":\"calculator\",\"input\":{\"expression\":\"2+3\"}}\n```",
        )
        .expect("tool call parses through fences");
        assert!(matches!(action, AgentOutput::Action(a) if a.tool == "calculator"));

        let prose = parse_json_mode_output("Sure: {\"final\":\"42\"} done")
            .expect("prose around JSON is tolerated");
        assert!(matches!(prose, AgentOutput::Finish(f) if f.output() == Some("42")));

        let array = parse_json_mode_output(
            r#"{"tool_calls":[{"name":"calculator","arguments":{"expression":"1+1"}},{"name":"calculator","arguments":{"expression":"2+2"}}]}"#,
        )
        .expect("tool_calls array parses");
        assert!(matches!(array, AgentOutput::Actions(actions) if actions.len() == 2));

        assert!(parse_json_mode_output("not json").is_err());
    }

    #[tokio::test]
    async fn json_mode_plan_parses_tool_call_then_final_answer() {
        let llm = ScriptedLLM::new(vec![
            json_reply(r#"{"tool":"calculator","input":{"expression":"2+3"}}"#),
            json_reply(r#"{"final":"5"}"#),
        ]);
        let agent = json_agent(llm.clone(), vec![Arc::new(Calculator::new())]);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "2 + 3".to_string());

        let output = agent.plan(&[], &inputs, None).await.unwrap();
        let action = match output {
            AgentOutput::Action(action) => action,
            other => panic!("expected Action, got {other:?}"),
        };
        assert_eq!(action.tool, "calculator");
        match &action.tool_input {
            ToolInput::Object { value } => assert_eq!(value["expression"], "2+3"),
            other => panic!("expected object input, got {other:?}"),
        }

        let step = AgentStep::new(action, "5".to_string());
        let output = agent.plan(&[step], &inputs, None).await.unwrap();
        assert!(matches!(output, AgentOutput::Finish(f) if f.output() == Some("5")));

        // The second prompt replays the tool call and the observation.
        let seen = llm.seen();
        assert_eq!(seen.len(), 2);
        assert!(seen[1]
            .iter()
            .any(|message| message.content.contains("\"tool\":\"calculator\"")));
        assert!(seen[1]
            .iter()
            .any(|message| message.content.contains("Observation: 5")));
    }

    fn json_reply_with_usage(content: &str, prompt: usize, completion: usize) -> LLMResult {
        let mut reply = json_reply(content);
        reply.token_usage = Some(TokenUsage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            ..TokenUsage::default()
        });
        reply
    }

    #[tokio::test]
    async fn d14_json_repair_distinguishes_missing_usage_from_no_retry() {
        use lc_core::observability::measurement::{measure_invocation, observe_plan, start_plan};
        for (missing, expected) in [(None, 0), (Some(0), 1), (Some(1), 1)] {
            let mut replies = vec![
                json_reply_with_usage("bad", 10, 1),
                json_reply_with_usage(r#"{"final":"ok"}"#, 20, 2),
            ];
            if let Some(index) = missing {
                replies[index as usize].token_usage = None;
            }
            let agent = json_agent(ScriptedLLM::new(replies), vec![Arc::new(Calculator::new())]);
            let (_, report) = measure_invocation(async {
                start_plan();
                let (answer, usage) = agent
                    .plan_measured(&[], &HashMap::from([("input".into(), "task".into())]), None)
                    .await;
                answer.unwrap();
                observe_plan(usage.as_ref());
            })
            .await;
            assert_eq!((report.plans, report.unmetered), (2, expected));
            assert_eq!(
                report.prompt_tokens,
                match missing {
                    None => 30,
                    Some(0) => 20,
                    _ => 10,
                }
            );
        }
    }

    #[tokio::test]
    async fn json_mode_invalid_json_gets_one_repair_round() {
        let llm = ScriptedLLM::new(vec![
            json_reply_with_usage("not json", 100, 0),
            json_reply_with_usage(r#"{"final":"ok"}"#, 200, 0),
        ]);
        let agent = json_agent(llm.clone(), vec![Arc::new(Calculator::new())]);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "hi".to_string());

        let (output, usage) = agent.plan_measured(&[], &inputs, None).await;
        let output = output.unwrap();
        assert!(matches!(output, AgentOutput::Finish(f) if f.output() == Some("ok")));
        let usage = usage.expect("repair usage must be reported");
        assert_eq!(usage.prompt_tokens, 300, "both calls must be counted");
        assert_eq!(usage.total_tokens, 300);

        let seen = llm.seen();
        assert_eq!(seen.len(), 2, "one repair round");
        assert!(seen[1]
            .iter()
            .any(|message| message.content.contains("not json")));
        assert!(seen[1]
            .iter()
            .any(|message| message.content.contains("not valid")));
    }

    #[tokio::test]
    async fn json_mode_plan_stream_buffers_protocol_json() {
        let llm = ScriptedLLM::new(vec![json_reply(r#"{"final":"buffered answer"}"#)]);
        let agent = json_agent(llm.clone(), vec![Arc::new(Calculator::new())]);

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "hi".to_string());
        let mut emitted = Vec::new();
        let mut on_token = |text: String| {
            emitted.push(text);
            Box::pin(async move {}) as Pin<Box<dyn Future<Output = ()> + Send>>
        };

        let output = agent
            .plan_stream(&[], &inputs, &mut on_token, None)
            .await
            .unwrap();

        assert!(matches!(output, AgentOutput::Finish(f) if f.output() == Some("buffered answer")));
        assert_eq!(
            emitted,
            vec!["buffered answer"],
            "only the final answer is emitted"
        );
        assert_eq!(llm.stream_calls(), 0, "protocol JSON is never streamed");
    }

    /// Model that declares the JSON tool protocol (as a provider does after
    /// `ToolsFallback::JsonMode`).
    struct JsonProtocolLLM;

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for JsonProtocolLLM {
        type Error = ProviderError;

        async fn invoke(
            &self,
            input: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.chat(input, config).await
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for JsonProtocolLLM {
        fn model_name(&self) -> &str {
            "json-protocol"
        }
        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn with_temperature(self, _: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _: usize) -> Self {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for JsonProtocolLLM {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult {
                content: String::new(),
                model: "json-protocol".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            Err(ProviderError::Config("streaming not used".to_string()))
        }

        fn uses_json_tool_protocol(&self) -> bool {
            true
        }
    }

    #[test]
    fn agent_auto_switches_to_json_when_provider_declares_it() {
        let llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync> =
            Arc::new(JsonProtocolLLM);
        let agent = FunctionCallingAgent::from_arc(llm, vec![Arc::new(Calculator::new())], None);
        assert_eq!(agent.tool_mode, ToolCallingMode::Json);
    }
}
