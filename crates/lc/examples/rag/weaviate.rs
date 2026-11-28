//! Weaviate vector store — configuration walkthrough.
//!
//! Requires the `weaviate` feature:
//! `cargo run --example rag_weaviate --features weaviate`
//!
//! This example does not contact a server; it shows how to construct the store.

use langchainrust::{WeaviateConfig, WeaviateVectorStore};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = WeaviateConfig::new("http://localhost:8080", "LcDocs", 768);
    if let Ok(key) = std::env::var("WEAVIATE_API_KEY") {
        config = config.with_api_key(key);
    }

    let store = WeaviateVectorStore::new(config);
    println!(
        "Weaviate store ready: class={} dims={}",
        store.config().class,
        store.config().dims
    );
    println!("Next: store.add_documents(docs, embeddings), then store.similarity_search(&vec, 5).");
    Ok(())
}
