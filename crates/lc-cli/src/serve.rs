//! `lc serve` — serve an OpenAI-compatible endpoint backed by a model or an agent.

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use axum::Router;
use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use futures_util::stream::once;
use futures_util::{Stream, StreamExt};
use std::collections::HashMap;

use langchainrust::agents::{openai_compat_router, AgentStreamEvent, ChatBackend, ModelBackend};
use langchainrust::chains::{BaseChain, LLMChain};
use langchainrust::core::language_models::{LLMResult, StreamChunk};
use langchainrust::mcp::MCPServer;
use langchainrust::prelude::*;
use langchainrust::schema::{Message, MessageType};
use langchainrust::A2AServer;
use serde_json::Value;

/// Adapts an [`AgentExecutor`] into a [`ChatBackend`] so an agent can be served
/// behind `/v1/chat/completions`. The agent's answer becomes the completion.
struct AgentBackend {
    executor: Arc<AgentExecutor>,
}

#[async_trait]
impl ChatBackend for AgentBackend {
    fn validate_messages(&self, messages: &[Message]) -> Result<(), String> {
        self.executor
            .validate_messages(messages)
            .map_err(|e| e.to_string())
    }

    async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> {
        let text = self
            .executor
            .invoke_messages(messages)
            .await
            .map_err(|e| e.to_string())?;
        Ok(LLMResult {
            content: text,
            model: "langchainrust-agent".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>, String> {
        let stream = self
            .executor
            .stream_messages(messages)
            .map_err(|e| e.to_string())?;
        let stream = stream
            .scan(false, |sent_text, event| {
                let output = match event {
                    Ok(AgentStreamEvent::Text { content }) => {
                        *sent_text = true;
                        Some(Ok(StreamChunk::new(content)))
                    }
                    Ok(AgentStreamEvent::FinalAnswer { content }) if !*sent_text => {
                        Some(Ok(StreamChunk::new(content)))
                    }
                    Ok(AgentStreamEvent::Error { message }) => Some(Err(message)),
                    Err(error) => Some(Err(error.to_string())),
                    _ => None,
                };
                std::future::ready(Some(output))
            })
            .filter_map(std::future::ready);
        Ok(Box::pin(stream))
    }
}

/// Last human message's text, or empty string.
fn last_human_text(messages: &[Message]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.message_type == MessageType::Human)
        .map(|m| m.content.clone())
        .unwrap_or_default()
}

/// Adapts an [`LLMChain`] into a [`ChatBackend`] so a chain can be served.
struct ChainBackend<C> {
    chain: Arc<C>,
}

#[async_trait]
impl<C> ChatBackend for ChainBackend<C>
where
    C: BaseChain + Send + Sync + 'static,
{
    async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> {
        let input = last_human_text(&messages);
        let mut inputs: HashMap<String, Value> = HashMap::new();
        inputs.insert("question".to_string(), Value::String(input));
        let outputs = self.chain.invoke(inputs).await.map_err(|e| e.to_string())?;
        let text = outputs
            .get("output")
            .and_then(Value::as_str)
            .or_else(|| outputs.get("result").and_then(Value::as_str))
            .or_else(|| outputs.values().find_map(Value::as_str))
            .unwrap_or_default()
            .to_string();
        Ok(LLMResult {
            content: text,
            model: "langchainrust-chain".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>, String> {
        let text = self.complete(messages).await?.content;
        let chunk = StreamChunk {
            text,
            thinking_content: None,
            token_usage: None,
            tool_calls: None,
            finish_reason: None,
        };
        Ok(Box::pin(once(async move { Ok(chunk) })))
    }
}

/// Optional Bearer-token gate on the whole router.
async fn bearer_auth(State(token): State<String>, req: Request, next: Next) -> Response {
    let authorized = req
        .headers()
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(|v| v == format!("Bearer {token}"))
        .unwrap_or(false);
    if authorized {
        next.run(req).await
    } else {
        StatusCode::UNAUTHORIZED.into_response()
    }
}

/// Builds the OpenAI client config so the served model id is the one actually
/// sent to the provider. Without `with_model`, the client independently reads
/// `OPENAI_MODEL` (defaulting to `gpt-3.5-turbo`) and would run a different
/// model than the one `/v1/models` advertises.
fn openai_config(model_id: &str) -> Result<OpenAIConfig, Box<dyn std::error::Error>> {
    Ok(OpenAIConfig::from_env_result()?.with_model(model_id))
}

pub async fn run(
    port: u16,
    model: Option<&str>,
    backend: &str,
    auth: Option<&str>,
    mcp_port: Option<u16>,
    a2a_port: Option<u16>,
) -> Result<(), Box<dyn std::error::Error>> {
    let model_id = model
        .map(str::to_string)
        .unwrap_or_else(|| std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o-mini".into()));

    let mut app: Router = match backend {
        "agent" => {
            let executor = Arc::new(
                AgentBuilder::new()
                    .llm(OpenAIChat::new(openai_config(&model_id)?))
                    .system("You are a concise assistant.")
                    .tool(Calculator::new())
                    .max_iterations(5)
                    .build_executor()?,
            );
            openai_compat_router(Arc::new(AgentBackend { executor }), model_id.clone())
        }
        "chain" => {
            let llm = OpenAIChat::new(openai_config(&model_id)?);
            let chain = Arc::new(LLMChain::new(
                llm,
                "Answer concisely in one sentence:\n{question}",
            ));
            openai_compat_router(Arc::new(ChainBackend { chain }), model_id.clone())
        }
        "model" => {
            let llm = Arc::new(OpenAIChat::new(openai_config(&model_id)?));
            openai_compat_router(Arc::new(ModelBackend::new(llm)), model_id.clone())
        }
        other => {
            return Err(format!(
                "unknown serve backend '{other}' (expected model, agent, or chain)"
            )
            .into())
        }
    };

    if let Some(token) = auth {
        app = app.layer(middleware::from_fn_with_state(
            token.to_string(),
            bearer_auth,
        ));
    }

    // Optional sidecar: MCP stateless HTTP server on a separate port.
    if let Some(mcp_port) = mcp_port {
        let mcp = Arc::new(
            MCPServer::new()
                .with_server_info("lc-cli", env!("CARGO_PKG_VERSION"))
                .with_tool(Arc::new(Calculator::new())),
        );
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", mcp_port)).await?;
        let url = mcp.serve_http(listener);
        println!("MCP stateless server: {url}");
    }

    // Optional sidecar: A2A agent server on a separate port (LLMChain skill).
    if let Some(a2a_port) = a2a_port {
        let llm = OpenAIChat::new(openai_config(&model_id)?);
        let chain = Arc::new(LLMChain::new(
            llm,
            "Answer concisely in one sentence:\n{question}",
        ));
        let a2a = A2AServer::new(chain as Arc<dyn BaseChain>);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", a2a_port)).await?;
        tokio::spawn(async move {
            let _ = a2a.serve_on(listener).await;
        });
        println!("A2A agent server: http://127.0.0.1:{a2a_port}");
    }

    let addr = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("OpenAI-compatible endpoint: http://{addr}/v1");
    println!("  GET  /v1/models");
    println!("  POST /v1/chat/completions");
    if auth.is_some() {
        println!("  auth: Bearer token required");
    }
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use langchainrust::agents::{AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent};
    use langchainrust::core::runnables::RunnableConfig;
    use std::future::Future;
    use std::sync::Mutex;
    use std::time::Duration;
    use tokio::sync::Notify;

    struct DelayedAgent {
        release: Arc<Notify>,
        seen: Arc<Mutex<Vec<Message>>>,
        fail: bool,
    }

    #[async_trait]
    impl BaseAgent for DelayedAgent {
        fn supports_chat_messages(&self) -> bool {
            true
        }

        async fn plan(
            &self,
            _: &[AgentStep],
            inputs: &HashMap<String, String>,
            _: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            *self.seen.lock().unwrap() =
                serde_json::from_str(&inputs["__lc_chat_messages"]).unwrap();
            Ok(AgentOutput::Finish(AgentFinish::new("first second", "")))
        }

        async fn plan_stream(
            &self,
            _: &[AgentStep],
            inputs: &HashMap<String, String>,
            on_token: &mut (dyn FnMut(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send),
            _: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            *self.seen.lock().unwrap() =
                serde_json::from_str(&inputs["__lc_chat_messages"]).unwrap();
            on_token("first".into()).await;
            self.release.notified().await;
            if self.fail {
                return Err(AgentError::Other("stream failed".into()));
            }
            on_token(" second".into()).await;
            Ok(AgentOutput::Finish(AgentFinish::new("first second", "")))
        }
    }

    /// The model id advertised by `/v1/models` must be the one the provider
    /// client is configured with, not the `OPENAI_MODEL` environment default.
    #[test]
    fn provider_config_uses_the_requested_model_over_env_default() {
        let old_key = std::env::var("OPENAI_API_KEY").ok();
        let old_model = std::env::var("OPENAI_MODEL").ok();
        std::env::set_var("OPENAI_API_KEY", "test-key");
        std::env::set_var("OPENAI_MODEL", "env-default-model");

        let config = openai_config("requested-model").unwrap();
        assert_eq!(config.model, "requested-model");

        match old_key {
            Some(value) => std::env::set_var("OPENAI_API_KEY", value),
            None => std::env::remove_var("OPENAI_API_KEY"),
        }
        match old_model {
            Some(value) => std::env::set_var("OPENAI_MODEL", value),
            None => std::env::remove_var("OPENAI_MODEL"),
        }
    }

    #[tokio::test]
    async fn agent_backend_streams_incrementally_with_history_and_errors() {
        for fail in [false, true] {
            let release = Arc::new(Notify::new());
            let seen = Arc::new(Mutex::new(Vec::new()));
            let agent = Arc::new(DelayedAgent {
                release: release.clone(),
                seen: seen.clone(),
                fail,
            });
            let backend = AgentBackend {
                executor: Arc::new(AgentExecutor::new(agent, vec![])),
            };
            let messages = vec![
                Message::human("budget 300"),
                Message::ai("understood"),
                Message::human("what budget?"),
            ];
            let mut stream = backend.stream_chat(messages.clone()).await.unwrap();
            let first = tokio::time::timeout(Duration::from_secs(2), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(first.text, "first");
            assert_eq!(*seen.lock().unwrap(), messages);
            assert!(
                tokio::time::timeout(Duration::from_millis(20), stream.next())
                    .await
                    .is_err()
            );
            release.notify_one();
            let next = tokio::time::timeout(Duration::from_secs(2), stream.next())
                .await
                .unwrap()
                .unwrap();
            if fail {
                assert!(next.unwrap_err().contains("stream failed"));
            } else {
                assert_eq!(next.unwrap().text, " second");
                assert!(stream.next().await.is_none());
            }
            assert_eq!(
                backend.complete(messages).await.unwrap().content,
                "first second"
            );
        }
    }
}
