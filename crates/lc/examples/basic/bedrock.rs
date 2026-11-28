//! AWS Bedrock provider — configuration walkthrough.
//!
//! Requires the `bedrock` feature:
//! `cargo run --example basic_bedrock --features bedrock`
//!
//! Credentials come from the AWS environment (AWS_REGION, AWS_ACCESS_KEY_ID,
//! AWS_SECRET_ACCESS_KEY, optional AWS_SESSION_TOKEN). This example does not
//! call the model.

use langchainrust::{BedrockChat, BedrockConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let llm = match BedrockChat::from_env_result() {
        Ok(llm) => llm,
        Err(_) => BedrockChat::new(BedrockConfig::new(
            "us-east-1",
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
        )),
    };

    println!("Bedrock model: {}", llm.model_id());
    println!("chat() and stream_chat() (converse-stream, AWS event-stream framing) are supported.");
    Ok(())
}
