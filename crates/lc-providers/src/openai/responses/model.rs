// src/language_models/openai/responses/model.rs
//! ResponsesModel struct and its trait implementations.
//!
//! Contains the core model type, constructors, message conversion,
//! request building, and all trait impls (Runnable, BaseLanguageModel,
//! BaseChatModel).

use async_trait::async_trait;
use futures_util::Stream;
use serde_json::json;
use std::pin::Pin;

use crate::sampling::SamplingOverride;
use lc_callbacks::RunType;
use lc_core::language_models::{
    BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk, TokenUsage,
};
use lc_core::runnables::{run_tree_from_config, Runnable};
use lc_core::tools::{ToolCall, ToolDefinition};
use lc_core::RunnableConfig;
use lc_schema::Message;

use super::types::{
    BuiltinTool, ResponsesApiResponse, ResponsesConfig, ResponsesContentPart, ResponsesError,
    ResponsesOutputItem, ResponsesStreamEvent,
};
use crate::provider_http::{
    provider_api_client, provider_request_options, provider_sse_client, resolve_provider_api_key,
};
use lc_core::http::HttpClient;

// ---------------------------------------------------------------------------
// ResponsesModel
// ---------------------------------------------------------------------------

/// OpenAI Responses API model.
///
/// Uses the `/v1/responses` endpoint which provides access to built-in
/// tools such as web search, file search, code interpreter, and computer
/// use alongside standard chat capabilities.
#[derive(Clone)]
pub struct ResponsesModel {
    pub(crate) config: ResponsesConfig,
    /// Buffered client for non-streaming calls (0.25.0: unified HTTP layer).
    http_api: HttpClient,
    /// SSE-profile client for streaming calls (establishment retries only).
    http_sse: HttpClient,
}

impl SamplingOverride for ResponsesModel {
    fn apply_sampling_overrides(&mut self, temperature: Option<f32>, max_tokens: Option<usize>) {
        if let Some(t) = temperature {
            self.config.temperature = Some(t);
        }
        if let Some(m) = max_tokens {
            self.config.max_tokens = Some(m);
        }
    }
}

impl ResponsesModel {
    /// Create a new model with the given configuration.
    pub fn new(config: ResponsesConfig) -> Self {
        Self {
            config,
            // 0.25.0: unified HTTP layer — bounded body, closed retriable
            // status set, Retry-After support, method-aware POST retries.
            http_api: provider_api_client(),
            http_sse: provider_sse_client(),
        }
    }

    /// Per-request auth/headers assembled from the provider config.
    ///
    /// # Errors
    /// Returns an error when the configured API key is empty (fail-fast before
    /// the wire instead of a silent 401).
    pub(crate) async fn request_options(
        &self,
    ) -> Result<lc_core::http::RequestOptions, ResponsesError> {
        let key = resolve_provider_api_key(
            self.config.credential_resolver.as_ref(),
            "openai",
            &self.config.api_key,
        )
        .await
        .map_err(ResponsesError::Api)?;
        provider_request_options(true, key.expose_secret(), &[]).map_err(ResponsesError::Api)
    }

    /// Maps a unified-layer error onto the Responses error enum while keeping
    /// the `HTTP {status}: {body}` message shape.
    fn map_http_error(err: lc_core::http::HttpError) -> ResponsesError {
        match err {
            lc_core::http::HttpError::Status { status, body }
            | lc_core::http::HttpError::Api(lc_core::http::ApiError { status, body, .. }) => {
                ResponsesError::Api(format!("HTTP {status}: {body}"))
            }
            other => ResponsesError::Http(other.to_string()),
        }
    }

    /// Create a model from environment variables.
    pub fn from_env() -> Result<Self, ResponsesError> {
        Ok(Self::new(ResponsesConfig::from_env()?))
    }

    /// Add a built-in tool, returning a new model instance.
    pub fn with_builtin_tool(mut self, tool: BuiltinTool) -> Self {
        self.config.builtin_tools.push(tool);
        self
    }

    /// Bind locally-executed function tools, returning a new model instance.
    ///
    /// The Responses API declares function tools flat (`type: "function"`,
    /// `name`, `description`, `parameters`) rather than under a nested
    /// `function` object as Chat Completions does, so the mapping is explicit.
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        let mut config = self.config.clone();
        config.tools = tools;
        Self {
            config,
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
        }
    }

    // -- Message conversion --------------------------------------------------

    /// Converts a [`Message`] into the **input item** (or items) the Responses
    /// API expects.
    ///
    /// Unlike Chat Completions, an assistant turn that requested tool calls is
    /// represented as separate `function_call` items (one per call) with
    /// `call_id`/`name`/`arguments`, **not** as a `tool_calls` array on the
    /// assistant message. Tool results replay as `function_call_output` items.
    pub(crate) fn message_to_input_items(message: &Message) -> Vec<serde_json::Value> {
        match &message.message_type {
            lc_schema::MessageType::System => vec![json!({
                "role": "system",
                "content": crate::media::message_text_projection(message),
            })],
            lc_schema::MessageType::Human => {
                // SCHEMA-01: ordered parts win when present. Each part maps to
                // its native Responses input item; parts without a native form
                // become deterministic `input_text` fallbacks.
                if !message.content_parts.is_empty() {
                    let content: Vec<serde_json::Value> = message
                        .content_parts
                        .iter()
                        .map(Self::human_part_to_content)
                        .collect();
                    return vec![json!({"role": "user", "content": content})];
                }
                if message.has_images() {
                    let mut content = vec![json!({"type": "input_text", "text": &message.content})];
                    for img in &message.images {
                        content.push(json!({
                            "type": "input_image",
                            "image_url": &img.url,
                        }));
                    }
                    vec![json!({"role": "user", "content": content})]
                } else {
                    vec![json!({"role": "user", "content": message.content})]
                }
            }
            lc_schema::MessageType::AI => {
                if !message.content_parts.is_empty() {
                    let mut items = Vec::new();
                    let mut part_calls = 0usize;
                    for part in &message.content_parts {
                        match part {
                            lc_schema::ContentPart::Text { text } if text.is_empty() => {}
                            lc_schema::ContentPart::Text { text } => items.push(json!({
                                "role": "assistant",
                                "content": text,
                            })),
                            lc_schema::ContentPart::ToolUse { id, name, input } => {
                                part_calls += 1;
                                items.push(json!({
                                    "type": "function_call",
                                    "call_id": id,
                                    "name": name,
                                    "arguments": input.to_string(),
                                }));
                            }
                            lc_schema::ContentPart::ToolResult {
                                tool_use_id,
                                content,
                            } => items.push(json!({
                                "type": "function_call_output",
                                "call_id": tool_use_id,
                                "output": content,
                            })),
                            other => items.push(json!({
                                "role": "assistant",
                                "content": crate::media::content_part_text_fallback(other),
                            })),
                        }
                    }
                    if part_calls == 0 {
                        if let Some(tool_calls) = &message.tool_calls {
                            for call in tool_calls {
                                items.push(json!({
                                    "type": "function_call",
                                    "call_id": call.id,
                                    "name": call.function.name,
                                    "arguments": call.function.arguments,
                                }));
                            }
                        }
                    }
                    // An empty, tool-less assistant turn still needs one item so
                    // the conversation shape does not collapse.
                    if items.is_empty() {
                        items.push(json!({
                            "role": "assistant",
                            "content": message.content,
                        }));
                    }
                    return items;
                }
                let mut items = Vec::new();
                if !message.content.is_empty() {
                    items.push(json!({
                        "role": "assistant",
                        "content": message.content,
                    }));
                }
                if let Some(tool_calls) = &message.tool_calls {
                    for call in tool_calls {
                        items.push(json!({
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        }));
                    }
                }
                // An empty, tool-less assistant turn still needs one item so
                // the conversation shape does not collapse.
                if items.is_empty() {
                    items.push(json!({
                        "role": "assistant",
                        "content": message.content,
                    }));
                }
                items
            }
            lc_schema::MessageType::Tool { tool_call_id } => {
                // SCHEMA-01: ToolResult parts each become their own
                // `function_call_output`, preserving the call pairing.
                if !message.content_parts.is_empty() {
                    let outputs: Vec<serde_json::Value> = message
                        .content_parts
                        .iter()
                        .filter_map(|part| match part {
                            lc_schema::ContentPart::ToolResult {
                                tool_use_id,
                                content,
                            } => Some(json!({
                                "type": "function_call_output",
                                "call_id": tool_use_id,
                                "output": content,
                            })),
                            _ => None,
                        })
                        .collect();
                    if !outputs.is_empty() {
                        return outputs;
                    }
                }
                vec![json!({
                    "type": "function_call_output",
                    "call_id": tool_call_id,
                    "output": message.content,
                })]
            }
        }
    }

    /// Maps one ordered part to a Responses API user content item.
    ///
    /// Text, images, base64 audio, and PDF files are native. Everything else
    /// (unresolved audio, video, tool blocks, thinking) becomes a deterministic
    /// `input_text` item so it is not silently dropped.
    fn human_part_to_content(part: &lc_schema::ContentPart) -> serde_json::Value {
        use lc_schema::ContentPart;

        match part {
            ContentPart::Text { text } => json!({"type": "input_text", "text": text}),
            ContentPart::Image { image } => {
                json!({"type": "input_image", "image_url": image.url})
            }
            ContentPart::Audio { audio } => match crate::media::data_uri_parts(&audio.url) {
                Some((mime, data)) => {
                    let format = crate::media::openai_audio_format(mime).unwrap_or("wav");
                    json!({
                        "type": "input_audio",
                        "input_audio": {"data": data, "format": format},
                    })
                }
                None => json!({
                    "type": "input_text",
                    "text": crate::media::content_part_text_fallback(part),
                }),
            },
            ContentPart::File { file } => {
                let filename = file
                    .name
                    .clone()
                    .unwrap_or_else(|| crate::media::filename_from_url(&file.url, "document.pdf"));
                json!({
                    "type": "input_file",
                    "file_data": file.url,
                    "filename": filename,
                })
            }
            ContentPart::Video { .. }
            | ContentPart::ToolUse { .. }
            | ContentPart::ToolResult { .. }
            | ContentPart::Thinking { .. } => json!({
                "type": "input_text",
                "text": crate::media::content_part_text_fallback(part),
            }),
        }
    }

    /// Single-item view of [`Self::message_to_input_items`], retained for
    /// callers/tests that only need the first item.
    #[allow(dead_code)] // test-facing single-item view
    pub(crate) fn message_to_input(message: &Message) -> serde_json::Value {
        Self::message_to_input_items(message)
            .into_iter()
            .next()
            .unwrap_or(serde_json::Value::Null)
    }

    // -- Request body --------------------------------------------------------

    /// Build the JSON request body for the Responses API.
    pub(crate) fn build_request_body(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> serde_json::Value {
        let input: Vec<serde_json::Value> = messages
            .iter()
            .flat_map(Self::message_to_input_items)
            .collect();

        let mut body = json!({
            "model": self.config.model,
            "input": input,
            "stream": stream,
        });

        if let Some(temp) = self.config.temperature {
            body["temperature"] = json!(temp);
        }

        if let Some(max) = self.config.max_tokens {
            body["max_output_tokens"] = json!(max);
        }

        if let Some(top_p) = self.config.top_p {
            body["top_p"] = json!(top_p);
        }

        if !self.config.builtin_tools.is_empty() || !self.config.tools.is_empty() {
            let mut tools: Vec<serde_json::Value> = self
                .config
                .builtin_tools
                .iter()
                .map(|t| t.to_api_value())
                .collect();
            for tool in &self.config.tools {
                let mut value = json!({
                    "type": "function",
                    "name": tool.function.name,
                });
                if let Some(description) = &tool.function.description {
                    value["description"] = json!(description);
                }
                if let Some(parameters) = &tool.function.parameters {
                    value["parameters"] = parameters.clone();
                }
                if let Some(strict) = tool.function.strict {
                    value["strict"] = json!(strict);
                }
                tools.push(value);
            }
            body["tools"] = json!(tools);
        }

        body
    }

    // -- Internal chat -------------------------------------------------------

    pub(crate) async fn chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<LLMResult, ResponsesError> {
        let url = format!("{}/responses", self.config.base_url);
        let body = self.build_request_body(messages, false);

        // 0.25.0: unified HTTP layer — retriable status set, Retry-After and
        // POST pre-dispatch-only retry semantics live in lc_core::http.
        let response = self
            .http_api
            .post_json_with(&url, &body, self.request_options().await?)
            .await
            .map_err(Self::map_http_error)?;

        let api_response: ResponsesApiResponse =
            serde_json::from_str(&response.body).map_err(|e| {
                let preview: String = response.body.chars().take(200).collect();
                ResponsesError::Parse(format!("{e} - body: {preview}"))
            })?;

        Self::parse_response(api_response)
    }

    /// Extracts every callable item from a completed response: custom
    /// function calls plus the built-in hosted-tool calls.
    fn extract_tool_calls(output: &[ResponsesOutputItem]) -> Option<Vec<ToolCall>> {
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        for item in output {
            match item {
                ResponsesOutputItem::FunctionCall(call) => {
                    tool_calls.push(
                        ToolCall::builder(&call.call_id)
                            .name(&call.name)
                            .arguments(&call.arguments)
                            .build(),
                    );
                }
                // 0.26.0 M7: these are provider-managed tools — the server has
                // ALREADY executed them and embedded the outcome in `arguments`
                // (query/status, code/results). Mark `server_executed` so an agent
                // feeding these back skips local re-execution / never reports
                // ToolNotFound for a tool it never registered locally.
                ResponsesOutputItem::WebSearchCall(call) => {
                    tool_calls.push(
                        ToolCall::builder(&call.id)
                            .name("web_search")
                            .server_executed(true)
                            .arguments(
                                json!({
                                    "query": call.query,
                                    "status": &call.status,
                                })
                                .to_string(),
                            )
                            .build(),
                    );
                }
                ResponsesOutputItem::FileSearchCall(call) => {
                    tool_calls.push(
                        ToolCall::builder(&call.id)
                            .name("file_search")
                            .server_executed(true)
                            .arguments(
                                json!({
                                    "query": call.query,
                                    "status": &call.status,
                                })
                                .to_string(),
                            )
                            .build(),
                    );
                }
                ResponsesOutputItem::CodeInterpreterCall(call) => {
                    tool_calls.push(
                        ToolCall::builder(&call.id)
                            .name("code_interpreter")
                            .server_executed(true)
                            .arguments(
                                json!({
                                    "code": call.code,
                                    "results": call.results,
                                    "status": call.status,
                                })
                                .to_string(),
                            )
                            .build(),
                    );
                }
                ResponsesOutputItem::ComputerCall(call) => {
                    tool_calls.push(
                        ToolCall::builder(&call.id)
                            .name("computer_use")
                            .server_executed(true)
                            .arguments(
                                json!({
                                    "action": call.action,
                                    "status": call.status,
                                })
                                .to_string(),
                            )
                            .build(),
                    );
                }
                // Text and reasoning items are not tool calls.
                ResponsesOutputItem::Message(_) | ResponsesOutputItem::Reasoning(_) => {}
            }
        }
        (!tool_calls.is_empty()).then_some(tool_calls)
    }

    /// Parse a completed Responses API response into an `LLMResult`.
    pub(crate) fn parse_response(
        api_response: ResponsesApiResponse,
    ) -> Result<LLMResult, ResponsesError> {
        let mut content = String::new();

        for item in &api_response.output {
            if let ResponsesOutputItem::Message(msg) = item {
                for part in &msg.content {
                    match part {
                        ResponsesContentPart::OutputText(text_part) => {
                            if !content.is_empty() {
                                content.push('\n');
                            }
                            content.push_str(&text_part.text);
                        }
                        ResponsesContentPart::Refusal(refusal) => {
                            if !content.is_empty() {
                                content.push('\n');
                            }
                            content.push_str(&format!("[Refusal: {}]", refusal.refusal));
                        }
                    }
                }
            }
        }

        let model = api_response.model.unwrap_or_else(|| "gpt-4o".to_string());

        let token_usage = api_response.usage.map(|u| TokenUsage {
            prompt_tokens: u.input_tokens,
            completion_tokens: u.output_tokens,
            total_tokens: u.total_tokens,
            ..TokenUsage::default()
        });

        Ok(LLMResult {
            content,
            model,
            token_usage,
            tool_calls: Self::extract_tool_calls(&api_response.output),
            thinking_content: None,
            finish_reason: None,
        })
    }

    // -- Internal stream -----------------------------------------------------

    #[allow(dead_code)] // in-crate tests still call the no-token variant
    pub(crate) async fn stream_chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<StreamChunk, ResponsesError>> + Send>>,
        ResponsesError,
    > {
        self.stream_chat_internal_with_cancel(messages, None).await
    }

    pub(crate) async fn stream_chat_internal_with_cancel(
        &self,
        messages: Vec<Message>,
        cancel: Option<lc_core::runnables::CancellationToken>,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<StreamChunk, ResponsesError>> + Send>>,
        ResponsesError,
    > {
        use crate::openai::sse::{SSEParser, SseByteFramer};
        use std::sync::{Arc, Mutex};

        let url = format!("{}/responses", self.config.base_url);
        let body = self.build_request_body(messages, true);

        // 0.25.0: unified HTTP layer. Retries cover establishment only; once
        // the response head arrives the stream runs without reconnecting.
        let byte_stream = self
            .http_sse
            .open_sse(&url, Some(&body), self.request_options().await?)
            .await
            .map_err(Self::map_http_error)?;

        let parser = Arc::new(Mutex::new((SSEParser::new(), SseByteFramer::new())));
        // M18: Use bounded channel to prevent OOM with slow consumers
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamChunk, ResponsesError>>(64);

        let parser_clone = parser.clone();
        tokio::spawn(async move {
            use futures_util::StreamExt;

            let mut byte_stream = byte_stream;
            // CORE-05: race each read against caller cancellation; returning
            // drops the response and closes the connection.
            // 0.22.0 audit fix (Medium): `[DONE]` must exit the outer loop.
            let mut done = false;
            // 0.25.0: require a terminal marker — response.completed,
            // response.failed, response.incomplete, error, or `[DONE]`. A
            // connection that closes first delivered a truncated answer;
            // reporting it as complete silently dropped model output.
            let mut saw_terminal = false;
            loop {
                let next = if let Some(token) = cancel.as_ref() {
                    tokio::select! {
                        _ = token.cancelled() => return,
                        next = byte_stream.next() => next,
                    }
                } else {
                    byte_stream.next().await
                };
                let Some(chunk_result) = next else { break };
                let chunk_bytes = match chunk_result {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        let _ = tx.send(Err(ResponsesError::Http(e.to_string()))).await;
                        return;
                    }
                };

                // H41: unwrap_or_else recovers from a poisoned mutex.
                // 0.22.0 C1: byte-layer framing; only complete events decode.
                let mut overflow: Option<String> = None;
                let events = {
                    let mut guard = parser_clone.lock().unwrap_or_else(|e| e.into_inner());
                    let mut out = Vec::new();
                    match guard.1.push(&chunk_bytes) {
                        Ok(texts) => {
                            for text in texts {
                                out.extend(guard.0.parse(&text));
                            }
                        }
                        // 0.26.0 M5: bounded framer — buffer overflow means a
                        // malformed/runaway stream; fail it after the guard drops.
                        Err(e) => overflow = Some(e.to_string()),
                    }
                    out
                };
                // guard is dropped here, before any await
                if let Some(msg) = overflow {
                    let _ = tx.send(Err(ResponsesError::Http(msg))).await;
                    return;
                }

                for event in events {
                    if event.is_done() {
                        done = true;
                        saw_terminal = true;
                        break;
                    }
                    match serde_json::from_str::<ResponsesStreamEvent>(&event.data) {
                        Ok(stream_event) => match stream_event {
                            ResponsesStreamEvent::OutputTextDelta(delta) => {
                                if tx.send(Ok(StreamChunk::new(delta.delta))).await.is_err() {
                                    return;
                                }
                            }
                            ResponsesStreamEvent::OutputItemDone(item_done) => {
                                // Completed output items include custom
                                // function calls (previously rejected by the
                                // enum) and hosted-tool calls; emit them as
                                // their own chunk so streaming tool use is
                                // not lost the way the old fold did.
                                if let Some(tool_calls) =
                                    Self::extract_tool_calls(std::slice::from_ref(&item_done.item))
                                {
                                    if tx
                                        .send(Ok(StreamChunk {
                                            thinking_content: None,
                                            text: String::new(),
                                            token_usage: None,
                                            tool_calls: Some(tool_calls),
                                            finish_reason: None,
                                        }))
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                            }
                            ResponsesStreamEvent::Completed(completed) => {
                                // Terminal event; emit token usage when carried.
                                // (returns below, so the terminal guard is moot.)
                                if let Some(usage) = completed.response.usage {
                                    let token_usage = TokenUsage {
                                        prompt_tokens: usage.input_tokens,
                                        completion_tokens: usage.output_tokens,
                                        total_tokens: usage.total_tokens,
                                        ..TokenUsage::default()
                                    };
                                    if tx
                                        .send(Ok(StreamChunk {
                                            thinking_content: None,
                                            text: String::new(),
                                            token_usage: Some(token_usage),
                                            tool_calls: None,
                                            finish_reason: None,
                                        }))
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                                return;
                            }
                            ResponsesStreamEvent::Failed(payload) => {
                                let _ = tx
                                    .send(Err(ResponsesError::Api(format!(
                                        "Response failed: {}",
                                        failed_event_message(&payload)
                                    ))))
                                    .await;
                                return;
                            }
                            ResponsesStreamEvent::Incomplete(payload) => {
                                let _ = tx
                                    .send(Err(ResponsesError::Api(format!(
                                        "Response incomplete: {}",
                                        incomplete_event_reason(&payload)
                                    ))))
                                    .await;
                                return;
                            }
                            ResponsesStreamEvent::Error(err) => {
                                // Top-level error events must never be
                                // swallowed; the model output is unusable.
                                let _ = tx
                                    .send(Err(ResponsesError::Api(format!(
                                        "Stream error: {}",
                                        err.message()
                                    ))))
                                    .await;
                                return;
                            }
                            // Other events are informational.
                            _ => {}
                        },
                        // Forward compatibility only covers event types this
                        // client does not know. A known content-bearing event
                        // whose payload is malformed must fail the stream:
                        // skipping it would silently lose text/tool calls while
                        // a later `response.completed` still ends successfully.
                        Err(e) => {
                            let event_type = serde_json::from_str::<serde_json::Value>(&event.data)
                                .ok()
                                .and_then(|value| {
                                    value
                                        .get("type")
                                        .and_then(serde_json::Value::as_str)
                                        .map(|ty| ty.to_string())
                                });
                            let known_content_event = event_type.as_deref().is_some_and(|ty| {
                                matches!(
                                    ty,
                                    "response.output_text.delta"
                                        | "response.output_item.done"
                                        | "response.completed"
                                        | "response.failed"
                                        | "response.incomplete"
                                        | "error"
                                )
                            });
                            if known_content_event {
                                let ty = event_type.as_deref().unwrap_or("unknown");
                                let _ = tx
                                    .send(Err(ResponsesError::Api(format!(
                                        "Malformed Responses SSE event '{ty}': {e}"
                                    ))))
                                    .await;
                                return;
                            }
                            log::debug!(
                                "skipping unparsable Responses SSE event (unknown type): {e}"
                            );
                        }
                    }
                }
                if done {
                    break;
                }
            }
            if !saw_terminal {
                let _ = tx
                    .send(Err(ResponsesError::StreamInterrupted(
                        "connection closed before a terminal response event".to_string(),
                    )))
                    .await;
            }
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Box::pin(stream))
    }
}

/// Best-effort message extraction from a `response.failed` event payload.
///
/// Real shape is `{"response":{"error":{"code","message"}}}`; tolerate a flat
/// `{"error":{"message"}}` from gateways.
fn failed_event_message(payload: &serde_json::Value) -> String {
    payload
        .get("response")
        .and_then(|r| r.get("error"))
        .or_else(|| payload.get("error"))
        .and_then(|e| e.get("message").and_then(|m| m.as_str()))
        .map(str::to_string)
        .unwrap_or_else(|| "unknown failure".to_string())
}

/// Best-effort reason extraction from a `response.incomplete` event payload:
/// `{"response":{"status":"incomplete","incomplete_details":{"reason":...}}}`.
fn incomplete_event_reason(payload: &serde_json::Value) -> String {
    payload
        .get("response")
        .and_then(|r| r.get("incomplete_details"))
        .and_then(|d| d.get("reason").and_then(|r| r.as_str()))
        .map(str::to_string)
        .unwrap_or_else(|| "unknown reason".to_string())
}

// ---------------------------------------------------------------------------
// Trait implementations
// ---------------------------------------------------------------------------

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for ResponsesModel {
    type Error = ResponsesError;

    async fn invoke(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat(input, config).await
    }

    async fn stream(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LLMResult, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;

        // 0.26.0 review 3.6: this path previously used `_config` and dropped the
        // caller's sampling overrides (temperature/max_output_tokens), so invoke
        // and stream disagreed on the same config. Apply them like `stream_chat`.
        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let model = effective.config.model.clone();
        let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
        let token_stream = effective
            .stream_chat_internal_with_cancel(input, cancel)
            .await?;

        // 0.25.0: pass chunks through as they arrive instead of folding the
        // whole stream into one buffered LLMResult (the old fold also dropped
        // usage and tool calls from every chunk).
        let stream = token_stream.map(move |result| {
            result.map(|chunk| LLMResult {
                content: chunk.text,
                model: model.clone(),
                token_usage: chunk.token_usage,
                tool_calls: chunk.tool_calls,
                thinking_content: chunk.thinking_content,
                finish_reason: chunk.finish_reason,
            })
        });

        Ok(Box::pin(stream))
    }
}

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for ResponsesModel {
    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        lc_core::token_counter::count_tokens(text).unwrap_or_else(|e| {
            // If the encoder fails to load, overestimate by byte length (better slightly high than silently counting 0, which would mislead routing/truncation)
            log::warn!("Token counting failed, falling back to byte-length estimation: {e}");
            text.len()
        })
    }

    fn temperature(&self) -> Option<f32> {
        self.config.temperature
    }

    fn max_tokens(&self) -> Option<usize> {
        self.config.max_tokens
    }

    fn with_temperature(mut self, temp: f32) -> Self {
        self.config.temperature = Some(temp);
        self
    }

    fn with_max_tokens(mut self, max: usize) -> Self {
        self.config.max_tokens = Some(max);
        self
    }
}

#[async_trait]
impl BaseChatModel for ResponsesModel {
    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let run_name = config
            .as_ref()
            .and_then(|c| c.run_name.clone())
            .unwrap_or_else(|| format!("{}:responses:chat", self.config.model));

        let mut run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.iter().map(|m| m.content.clone()).collect::<Vec<_>>(),
                "model": self.config.model,
            }),
            config.as_ref(),
        );

        if let Some(ref cfg) = config {
            if let Some(ref callbacks) = cfg.callbacks {
                for handler in callbacks.handlers() {
                    handler.on_llm_start(&run, &messages).await;
                }
            }
        }

        // M-13: apply per-invocation sampling overrides (see
        // [`crate::sampling::with_sampling_overrides`]). Without this,
        // `config.temperature` / `max_tokens` are silently ignored for the
        // Responses backend.
        let effective = crate::sampling::with_sampling_overrides(self, &config);

        let result = effective.chat_internal(messages.clone()).await;

        match result {
            Ok(response) => {
                run.end(json!({
                    "content": &response.content,
                    "model": &response.model,
                    "token_usage": &response.token_usage,
                }));

                if let Some(ref cfg) = config {
                    if let Some(ref callbacks) = cfg.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_llm_end(&run, &response.content).await;
                        }
                    }
                }

                Ok(response)
            }
            Err(e) => {
                run.end_with_error(e.to_string());

                if let Some(ref cfg) = config {
                    if let Some(ref callbacks) = cfg.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_llm_error(&run, &e.to_string()).await;
                        }
                    }
                }

                Err(e)
            }
        }
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;
        let run_name = config
            .as_ref()
            .and_then(|c| c.run_name.clone())
            .unwrap_or_else(|| format!("{}:responses:stream", self.config.model));

        let run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.len(),
                "model": self.config.model,
            }),
            config.as_ref(),
        );

        if let Some(ref cfg) = config {
            if let Some(ref callbacks) = cfg.callbacks {
                for handler in callbacks.handlers() {
                    handler.on_llm_start(&run, &messages).await;
                }
            }
        }

        // M-13: apply per-invocation sampling overrides on the streaming path too.
        let effective = crate::sampling::with_sampling_overrides(self, &config);

        let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
        let stream = effective
            .stream_chat_internal_with_cancel(messages, cancel)
            .await?;

        let callbacks = config.and_then(|c| c.callbacks);
        let stream = stream.then(move |token_result| {
            let cbs = callbacks.clone();
            let run = run.clone();
            async move {
                if let Some(ref cbs) = cbs {
                    if let Ok(ref token) = token_result {
                        for handler in cbs.handlers() {
                            handler.on_llm_new_token(&run, &token.text).await;
                        }
                    }
                }
                token_result
            }
        });

        Ok(Box::pin(stream))
    }

    fn bind_tools(
        &self,
        tools: Vec<ToolDefinition>,
    ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
        Some(Box::new(ResponsesModel::bind_tools(self, tools)))
    }
}
