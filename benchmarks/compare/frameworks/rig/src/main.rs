use rig_core::completion::CompletionRequest;
use rig_core::providers::openai::OpenAI;

#[tokio::main]
async fn main() {
    let model = OpenAI::from_env().unwrap().chat("m");
    let _ = model.call(CompletionRequest::new("hi")).await;
}
