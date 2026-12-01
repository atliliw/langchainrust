// lc-providers/src/openai/chat/structured.rs
//! Structured output support for the OpenAI chat provider.

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use std::marker::PhantomData;

use crate::openai::OpenAIConfig;
use lc_core::http::HttpClient;
use lc_core::tools::StructuredOutput;
use lc_schema::Message;

use super::{OpenAIChat, OpenAIError};

/// Method for structured output calls
pub struct StructuredOutputMethod<T: DeserializeOwned + JsonSchema> {
    pub(crate) config: OpenAIConfig,
    pub(crate) http_api: HttpClient,
    pub(crate) http_sse: HttpClient,
    pub(crate) _phantom: PhantomData<T>,
}

impl<T: DeserializeOwned + JsonSchema> StructuredOutputMethod<T> {
    /// Invokes the chat API and parses the response into the structured type `T`.
    ///
    /// A reply that is not valid JSON gets exactly one repair round: the raw
    /// reply is replayed and the schema is injected again. This is what makes
    /// the `structured_output -> PromptAndParse` fallback usable end to end.
    pub async fn invoke(&self, messages: Vec<Message>) -> Result<T, OpenAIError> {
        let chat = OpenAIChat {
            config: self.config.clone(),
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
        };

        let result = chat.chat_internal(messages.clone()).await?;
        let structured = StructuredOutput::<T>::new(result);
        match structured.parse() {
            Ok(value) => Ok(value),
            Err(first_error) => {
                let previous = structured.raw_content().to_string();
                let schema = serde_json::to_value(schemars::schema_for!(T))
                    .unwrap_or(serde_json::Value::Null);

                let mut repair_messages = messages;
                if !previous.is_empty() {
                    repair_messages.push(Message::ai(previous));
                }
                repair_messages.push(Message::human(format!(
                    "Your previous response could not be parsed as JSON ({first_error}). \
                     Return ONLY valid JSON matching this schema, with no markdown \
                     fences or explanation:\n{schema}"
                )));

                let repaired = chat.chat_internal(repair_messages).await?;
                StructuredOutput::<T>::new(repaired)
                    .parse()
                    .map_err(|second_error| {
                        OpenAIError::Parse(format!(
                            "structured output parse failed after one repair: \
                             first={first_error}; second={second_error}"
                        ))
                    })
            }
        }
    }
}
