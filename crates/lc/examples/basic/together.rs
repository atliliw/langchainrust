//! TogetherChat example (D1). Requires TOGETHER_API_KEY.
//!
//! # Run
//! ```bash
//! cargo run --example basic_together
//! ```

use langchainrust::{Message, TogetherChat};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = TogetherChat::together_from_env()?;
    let reply = model
        .chat(vec![Message::human("Say hello in one sentence.")], None)
        .await?;
    println!("{}", reply.content);
    Ok(())
}
