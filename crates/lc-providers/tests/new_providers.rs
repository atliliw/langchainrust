//! D1 offline cassettes for the OpenAI-compatible presets added in v0.32.0:
//! Together, Fireworks, HuggingFace router, llama.cpp, and Vertex AI.

#[allow(dead_code)]
mod common;

use common::{routes, MockResponse, Routes};
use lc_core::language_models::BaseChatModel;
use lc_providers::{
    FireworksChat, HuggingFaceChat, LlamaCppChat, OpenAICompatibleConfig, TogetherChat, VertexChat,
};
use lc_schema::Message;

const COMPLETION: &str = r#"{
    "id":"chatcmpl_new","object":"chat.completion","created":1,
    "model":"cassette-model",
    "choices":[{"index":0,"message":{"role":"assistant","content":"hello from cassette"},
                "finish_reason":"stop"}],
    "usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}
}"#;

/// Spawns a mock server for `route_path` and returns the base URL ending at
/// `base_suffix` (usually `/v1`), so the provider appends `/chat/completions`.
async fn mock_base(base_suffix: &str, route_path: &str) -> String {
    let routes: Routes = routes::build(vec![(
        route_path.to_string(),
        MockResponse::json(200, COMPLETION),
    )]);
    let addr = common::spawn_mock_server(routes).await;
    format!("http://127.0.0.1:{}{}", addr.port(), base_suffix)
}

async fn assert_completion<M>(model: &M)
where
    M: BaseChatModel,
    M::Error: std::fmt::Debug,
{
    let result = model
        .chat(vec![Message::human("hi")], None)
        .await
        .expect("preset chat should work offline");
    assert_eq!(result.content, "hello from cassette");
    let usage = result.token_usage.expect("usage is captured");
    assert_eq!(usage.total_tokens, 10);
}

#[tokio::test]
async fn together_preset_maps_completions() {
    let base = mock_base("/v1", "/v1/chat/completions").await;
    let model = TogetherChat::new(
        OpenAICompatibleConfig::together("sk-test", "meta-llama/Llama-3.3-70B-Instruct-Turbo")
            .with_base_url(base),
    );
    assert_completion(&model).await;
    assert_eq!(model.provider_label(), "together");
}

#[tokio::test]
async fn fireworks_preset_maps_completions() {
    let base = mock_base("/v1", "/v1/chat/completions").await;
    let model = FireworksChat::new(
        OpenAICompatibleConfig::fireworks(
            "sk-test",
            "accounts/fireworks/models/llama-v3p3-70b-instruct",
        )
        .with_base_url(base),
    );
    assert_completion(&model).await;
    assert_eq!(model.provider_label(), "fireworks");
}

#[tokio::test]
async fn huggingface_preset_maps_completions() {
    let base = mock_base("/v1", "/v1/chat/completions").await;
    let model = HuggingFaceChat::new(
        OpenAICompatibleConfig::huggingface("hf-test", "meta-llama/Llama-3.3-70B-Instruct")
            .with_base_url(base),
    );
    assert_completion(&model).await;
    assert_eq!(model.provider_label(), "huggingface");
}

#[tokio::test]
async fn llama_cpp_preset_is_keyless_and_maps_completions() {
    let base = mock_base("/v1", "/v1/chat/completions").await;
    let config = OpenAICompatibleConfig::llama_cpp("local-model").with_base_url(base);
    assert!(config.api_key.is_none(), "llama.cpp is keyless by default");
    let model = LlamaCppChat::new(config);
    assert_completion(&model).await;
    assert_eq!(model.provider_label(), "llama-cpp");
}

#[tokio::test]
async fn vertex_preset_builds_project_scoped_url_and_maps_completions() {
    let path = "/v1/projects/demo/locations/us-central1/endpoints/openapi";
    let base = mock_base(path, &format!("{path}/chat/completions")).await;
    let model = VertexChat::new(
        OpenAICompatibleConfig::vertex(
            "ya29.token",
            "demo",
            "us-central1",
            "google/gemini-2.5-flash",
        )
        .with_base_url(base),
    );
    assert_completion(&model).await;
    assert_eq!(model.provider_label(), "vertex");
}
