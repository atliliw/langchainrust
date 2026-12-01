//! FireworksChat example (D1). Requires FIREWORKS_API_KEY.
//!
//! # Run
//! ```bash
//! cargo run --example basic_fireworks
//! ```

use langchainrust::{FireworksChat, Message};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = FireworksChat::fireworks_from_env()?;
    let reply = model
        .chat(vec![Message::human("Say hello in one sentence.")], None)
        .await?;
    println!("{}", reply.content);
    Ok(())
}
