//! VertexChat example (D1). Requires VERTEX_ACCESS_TOKEN / VERTEX_PROJECT / VERTEX_LOCATION.
//!
//! # Run
//! ```bash
//! cargo run --example basic_vertex
//! ```

use langchainrust::{Message, VertexChat};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = VertexChat::vertex_from_env()?;
    let reply = model
        .chat(vec![Message::human("Say hello in one sentence.")], None)
        .await?;
    println!("{}", reply.content);
    Ok(())
}
