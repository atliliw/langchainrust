//! llama.cpp example (D1): start `llama-server -m model.gguf --port 8080`.
//!
//! # Run
//! ```bash
//! cargo run --example basic_llama_cpp
//! ```

use langchainrust::{LlamaCppChat, Message};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = LlamaCppChat::llama_cpp_from_env()?;
    let reply = model
        .chat(vec![Message::human("Say hello in one sentence.")], None)
        .await?;
    println!("{}", reply.content);
    Ok(())
}
