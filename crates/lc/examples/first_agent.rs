//! Offline walkthrough. The calculator runs locally and the model replies are scripted.
use langchainrust::{prelude::*, testing::ScriptedChat};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = ScriptedChat::new([
        r#"{"tool":"calculator","input":{"expression":"6 * 7"}}"#,
        r#"{"final":42}"#,
    ]);
    let app = AgentApplication::build(
        AgentBuilder::new()
            .llm(model)
            .tool(Calculator::new())
            .tool_mode(ToolCallingMode::Json),
    )?
    .json::<u32>();

    let answer = app.invoke("What is 6 * 7?").await?;
    println!("{answer}");
    Ok(())
}
