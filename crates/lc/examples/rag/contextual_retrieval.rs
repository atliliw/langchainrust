//! Contextual Retrieval example — an index-time context prefix fixes an
//! ambiguous chunk.
//!
//! The raw chunk ("It grew 3% year over year.") loses to a decoy because it
//! never names its subject. A mock model writes the missing subject into the
//! indexed content, and the same BM25 query now ranks the right chunk first.
//!
//! Everything runs offline.
//!
//! # Run
//! ```bash
//! cargo run --example rag_contextual_retrieval
//! ```

use async_trait::async_trait;
use futures_util::Stream;
use langchainrust::language_models::ProviderError;
use langchainrust::retrieval::{ChunkedBM25Retriever, ChunkedDocumentStore, ContextualEnhancer};
use langchainrust::{
    BaseChatModel, BaseLanguageModel, Document, LLMResult, Message, Runnable, RunnableConfig,
    StreamChunk,
};
use std::pin::Pin;
use std::sync::Arc;

/// Offline model: always returns the situating context.
#[derive(Clone)]
struct MockContextModel {
    reply: String,
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for MockContextModel {
    type Error = ProviderError;

    async fn invoke(
        &self,
        _input: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        Ok(LLMResult {
            content: self.reply.clone(),
            model: "mock-context".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }
}

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for MockContextModel {
    fn model_name(&self) -> &str {
        "mock-context"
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
impl BaseChatModel for MockContextModel {
    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        <Self as Runnable<Vec<Message>, LLMResult>>::invoke(self, messages, config).await
    }

    async fn stream_chat(
        &self,
        _messages: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        Err(ProviderError::Config("streaming not supported".to_string()))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Contextual Retrieval example ===\n");

    let ambiguous = Document::new("It grew 3% year over year.").with_id("ambiguous");
    let decoy = Document::new("Acme division is a large organization.").with_id("decoy");
    let query = "Acme division revenue";

    let enhancer = ContextualEnhancer::new(MockContextModel {
        reply: "This chunk reports Acme division revenue for Q3.".to_string(),
    });
    let enhanced = enhancer
        .enhance_documents(std::slice::from_ref(&ambiguous))
        .await
        .into_iter()
        .next()
        .expect("one document");

    println!("original chunk : {}", ambiguous.content);
    println!(
        "enhanced chunk : {}\n",
        enhanced.content.replace('\n', " ⏎ ")
    );

    let store = Arc::new(ChunkedDocumentStore::new());
    let mut raw = ChunkedBM25Retriever::new(store.clone());
    raw.add_documents(vec![ambiguous, decoy.clone()])?;
    let raw_hits = raw.search(query, 2);

    let mut contextual = ChunkedBM25Retriever::new(store);
    contextual.add_documents(vec![enhanced, decoy])?;
    let contextual_hits = contextual.search(query, 2);

    println!("query: {query}\n");
    println!("raw index top hit      : {}", raw_hits[0].content());
    println!(
        "contextual index top hit: {}",
        contextual_hits[0].content().replace('\n', " ⏎ ")
    );

    assert!(
        raw_hits[0].content().contains("organization"),
        "without context the decoy wins"
    );
    assert!(
        contextual_hits[0].content().contains("It grew 3%"),
        "with context the ambiguous chunk wins"
    );
    println!("\nContextual prefix turned a retrieval miss into a hit.");
    Ok(())
}
