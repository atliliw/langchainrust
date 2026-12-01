use langchainrust::{BaseChatModel, Message, OpenAIChat, OpenAIConfig};

#[tokio::main]
async fn main() {
    let llm = OpenAIChat::new(OpenAIConfig::new("k"));
    let _ = llm.chat(vec![Message::human("hi".to_string())], None).await;
}
