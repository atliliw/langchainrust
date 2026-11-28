//! HuggingFaceChat example (D1). Requires HF_TOKEN.
//!
//! # Run
//! ```bash
//! cargo run --example basic_huggingface
//! ```

use langchainrust::{HuggingFaceChat, Message};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = HuggingFaceChat::huggingface_from_env()?;
    let reply = model
        .chat(vec![Message::human("Say hello in one sentence.")], None)
        .await?;
    println!("{}", reply.content);
    Ok(())
}
