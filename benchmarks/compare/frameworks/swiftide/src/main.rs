use swiftide::chat_completion::{ChatCompletionRequest, ChatMessage};
use swiftide::integrations::openai::OpenAI;
use swiftide::traits::ChatCompletion;

#[tokio::main]
async fn main() {
    let client = OpenAI::builder()
        .default_prompt_model("m")
        .build()
        .unwrap();
    let req = ChatCompletionRequest::from(vec![ChatMessage::new_user("hi")]);
    let _ = client.complete(&req).await;
}
