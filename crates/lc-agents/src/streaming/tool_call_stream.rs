//! StreamingFunctionCallingAgent - streaming output agent

use std::pin::Pin;
use std::sync::Arc;

use futures_util::{Stream, StreamExt};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use lc_core::language_models::BaseChatModel;
use lc_core::runnables::RunnableConfig;
use lc_providers::ProviderError;
use lc_schema::Message;

use super::state::{AgentStreamEvent, ToolCallState};

/// Streaming Function Calling Agent
///
/// Streams LLM text (token by token), then emits FinalAnswer at the end.
/// Tool-call state is exposed via `AgentStreamEvent::ToolCall`.
/// Works with any LLM provider implementing `BaseChatModel`.
pub struct StreamingFunctionCallingAgent {
    llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
}

impl StreamingFunctionCallingAgent {
    /// Creates a new Streaming Function Calling Agent
    ///
    /// # Backward compatibility
    /// Old code `StreamingFunctionCallingAgent::new(openai_chat)` still works.
    pub fn new<L>(llm: L) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self {
            llm: lc_providers::wrap_chat_model(llm),
        }
    }

    /// Creates an agent from a wrapped `Arc<dyn BaseChatModel>`
    pub fn from_arc(llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>) -> Self {
        Self { llm }
    }

    /// Streams execution: returns an event stream
    pub async fn invoke_stream(
        &self,
        input: String,
    ) -> Pin<Box<dyn Stream<Item = AgentStreamEvent> + Send>> {
        self.invoke_stream_with_config(input, None).await
    }

    /// Streams execution with a [`RunnableConfig`] so the streamed LLM call
    /// emits `on_llm_start/end` to the configured callbacks/OTel backend
    /// (T6, v0.23.0).
    pub async fn invoke_stream_with_config(
        &self,
        input: String,
        config: Option<&RunnableConfig>,
    ) -> Pin<Box<dyn Stream<Item = AgentStreamEvent> + Send>> {
        let (tx, rx) = mpsc::channel(32);
        let llm = self.llm.clone();
        let messages = vec![Message::human(input)];
        // The spawned task is `'static`, so the config must be owned here.
        let config = config.cloned();

        tokio::spawn(async move {
            // A disconnected client may never receive another token. Wake
            // on receiver closure both before and after the first response.
            let response = tokio::select! {
                biased;
                _ = tx.closed() => return,
                response = llm.stream_chat(messages, config) => response,
            };
            let mut stream = match response {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx
                        .send(AgentStreamEvent::Error {
                            message: format!("Stream initialization failed: {}", e),
                        })
                        .await;
                    return;
                }
            };

            let mut full = String::new();
            // FA-108: a model-stream error is a terminal failure. The partial
            // text already emitted stays on the wire (it was real model output),
            // but the stream must not finish with a `FinalAnswer` — that would
            // present a failed call as a successful answer.
            let mut failed = false;

            'stream: loop {
                let Some(chunk) = (tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    chunk = stream.next() => chunk,
                }) else {
                    break;
                };
                match chunk {
                    Ok(chunk) => {
                        // Preserve the text delta, even when the same chunk also
                        // carries tool calls (FA-109).
                        if !chunk.text.is_empty() {
                            full.push_str(&chunk.text);
                            if tx
                                .send(AgentStreamEvent::Text {
                                    content: chunk.text,
                                })
                                .await
                                .is_err()
                            {
                                break 'stream;
                            }
                        }

                        // FA-109: surface model-requested tool calls. The chunk
                        // carries complete calls (providers accumulate streaming
                        // deltas), so emit `Started` and then either the parsed
                        // arguments (`ArgumentsComplete`) or the raw argument
                        // string when it is not valid JSON
                        // (`ArgumentsStreaming`).
                        if let Some(tool_calls) = chunk.tool_calls {
                            for call in tool_calls {
                                let tool_name = call.name().to_string();
                                let call_id = call.id.clone();
                                if tx
                                    .send(AgentStreamEvent::ToolCall {
                                        state: ToolCallState::Started {
                                            tool_name: tool_name.clone(),
                                            call_id: call_id.clone(),
                                        },
                                    })
                                    .await
                                    .is_err()
                                {
                                    break 'stream;
                                }

                                let arguments = call.arguments().to_string();
                                let state = match call.parse_arguments::<serde_json::Value>() {
                                    Ok(args) => ToolCallState::ArgumentsComplete {
                                        tool_name,
                                        call_id,
                                        args,
                                    },
                                    Err(_) => ToolCallState::ArgumentsStreaming {
                                        tool_name,
                                        call_id,
                                        partial_args: arguments,
                                    },
                                };
                                if tx.send(AgentStreamEvent::ToolCall { state }).await.is_err() {
                                    break 'stream;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx
                            .send(AgentStreamEvent::Error {
                                message: format!("Stream error: {}", e),
                            })
                            .await;
                        failed = true;
                        break;
                    }
                }
            }

            // FA-108: on error, `Error` is the terminal event. No FinalAnswer.
            if failed {
                return;
            }

            let _ = tx
                .send(AgentStreamEvent::FinalAnswer { content: full })
                .await;
        });

        Box::pin(ReceiverStream::new(rx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::stream;
    use lc_core::language_models::{BaseLanguageModel, LLMResult, StreamChunk};
    use lc_core::runnables::Runnable;
    use lc_shared::ToolCall;

    #[test]
    fn test_new() {
        let llm = lc_providers::OpenAIChat::new(lc_providers::OpenAIConfig::default());
        let _agent = StreamingFunctionCallingAgent::new(llm);
    }

    /// One scripted model-stream item.
    #[derive(Clone)]
    enum ScriptItem {
        Text(String),
        TextAndTools(String, Vec<ToolCall>),
        Error(String),
    }

    /// Offline chat model that replays a scripted stream.
    #[derive(Clone)]
    struct ScriptedModel {
        items: Vec<ScriptItem>,
        stall: Option<(bool, mpsc::Sender<()>)>,
    }

    impl ScriptedModel {
        fn new(items: Vec<ScriptItem>) -> Self {
            Self { items, stall: None }
        }
    }

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for ScriptedModel {
        type Error = ProviderError;

        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult::default())
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for ScriptedModel {
        fn model_name(&self) -> &str {
            "scripted"
        }

        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }

        fn with_temperature(self, _temp: f32) -> Self
        where
            Self: Sized,
        {
            self
        }

        fn with_max_tokens(self, _max: usize) -> Self
        where
            Self: Sized,
        {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for ScriptedModel {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult::default())
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            if let Some((before_response, probe)) = &self.stall {
                if *before_response {
                    probe.send(()).await.unwrap();
                    return std::future::pending().await;
                }
                let probe = probe.clone();
                return Ok(Box::pin(stream::once(async move {
                    probe.send(()).await.unwrap();
                    std::future::pending().await
                })));
            }
            let items = self.items.clone();
            Ok(Box::pin(stream::iter(items.into_iter().map(
                |item| match item {
                    ScriptItem::Text(text) => Ok(StreamChunk::new(text)),
                    ScriptItem::TextAndTools(text, tool_calls) => Ok(StreamChunk {
                        text,
                        tool_calls: Some(tool_calls),
                        ..StreamChunk::default()
                    }),
                    ScriptItem::Error(message) => Err(ProviderError::Config(message)),
                },
            ))))
        }
    }

    #[tokio::test]
    async fn dropping_stream_releases_pending_model_and_pending_chunk() {
        for before_response in [true, false] {
            let (tx, mut probe) = mpsc::channel(1);
            let agent = StreamingFunctionCallingAgent::from_arc(Arc::new(ScriptedModel {
                items: vec![],
                stall: Some((before_response, tx)),
            }));
            let events = agent.invoke_stream("hi".into()).await;
            drop(agent);
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                assert_eq!(probe.recv().await, Some(()));
                drop(events);
                assert_eq!(probe.recv().await, None);
            })
            .await
            .expect("dropping events must release the pending model");
        }
    }

    /// FA-108: an error after partial text ends the stream with `Error`; the
    /// partial text must not be reported as a successful `FinalAnswer`.
    #[tokio::test]
    async fn stream_error_after_partial_text_does_not_emit_final_answer() {
        let agent = StreamingFunctionCallingAgent::from_arc(Arc::new(ScriptedModel::new(vec![
            ScriptItem::Text("partial".to_string()),
            ScriptItem::Error("boom".to_string()),
        ])));

        let events: Vec<AgentStreamEvent> =
            agent.invoke_stream("hi".to_string()).await.collect().await;

        assert!(
            events.iter().any(
                |event| matches!(event, AgentStreamEvent::Text { content } if content == "partial")
            ),
            "partial text should still be streamed: {events:?}"
        );
        assert!(
            events.iter().any(
                |event| matches!(event, AgentStreamEvent::Error { message } if message.contains("boom"))
            ),
            "the model error must be reported: {events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentStreamEvent::FinalAnswer { .. })),
            "a failed stream must not end with a successful FinalAnswer: {events:?}"
        );
        assert!(matches!(
            events.last(),
            Some(AgentStreamEvent::Error { .. })
        ));
    }

    /// FA-109: tool calls carried by a stream chunk are surfaced as
    /// `ToolCall` events, and the same chunk's text is preserved.
    #[tokio::test]
    async fn model_tool_calls_are_emitted_alongside_text() {
        let call = ToolCall::builder("call_1")
            .name("calculator")
            .arguments(r#"{"expression":"2 + 3"}"#)
            .build();
        let agent = StreamingFunctionCallingAgent::from_arc(Arc::new(ScriptedModel::new(vec![
            ScriptItem::TextAndTools("I will calculate. ".to_string(), vec![call]),
        ])));

        let events: Vec<AgentStreamEvent> =
            agent.invoke_stream("hi".to_string()).await.collect().await;

        assert!(
            events.iter().any(
                |event| matches!(event, AgentStreamEvent::Text { content } if content == "I will calculate. ")
            ),
            "text in a tool-call chunk must be preserved: {events:?}"
        );
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentStreamEvent::ToolCall {
                    state: ToolCallState::Started { tool_name, call_id }
                } if tool_name == "calculator" && call_id == "call_1"
            )),
            "tool call Started event missing: {events:?}"
        );
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentStreamEvent::ToolCall {
                    state: ToolCallState::ArgumentsComplete { args, .. }
                } if args["expression"] == "2 + 3"
            )),
            "tool call ArgumentsComplete event missing: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, AgentStreamEvent::FinalAnswer { .. })),
            "a successful stream should still end with FinalAnswer: {events:?}"
        );
    }

    /// A tool call whose arguments are not valid JSON is still surfaced; the
    /// raw string arrives as `ArgumentsStreaming`.
    #[tokio::test]
    async fn unparseable_tool_arguments_are_surfaced_as_streaming_state() {
        let call = ToolCall::builder("call_2")
            .name("code")
            .arguments("not json")
            .build();
        let agent = StreamingFunctionCallingAgent::from_arc(Arc::new(ScriptedModel::new(vec![
            ScriptItem::TextAndTools(String::new(), vec![call]),
        ])));

        let events: Vec<AgentStreamEvent> =
            agent.invoke_stream("hi".to_string()).await.collect().await;

        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentStreamEvent::ToolCall {
                    state: ToolCallState::ArgumentsStreaming { partial_args, .. }
                } if partial_args == "not json"
            )),
            "unparseable arguments must still be exposed: {events:?}"
        );
    }
}
