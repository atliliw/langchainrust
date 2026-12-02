//! `lc-runtime` binary: serve a chat model behind the OpenAI-compatible API.

use std::sync::Arc;

use lc_runtime::{run, MemorySessionStore, ModelBackend, RuntimeConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let config = RuntimeConfig::load()?;
    if config.api_keys.is_empty() {
        log::warn!(
            "authentication is disabled; set [auth].api_keys or LC_RUNTIME_API_KEYS before exposing the service"
        );
    }
    let client = lc_providers::LLMClient::from_env()?;
    let backend = Arc::new(ModelBackend::new(client.into_inner()));
    let sessions = Arc::new(
        MemorySessionStore::new(config.max_messages).with_max_sessions(config.max_sessions),
    );
    run(backend, config, sessions).await
}
