//! Elasticsearch / OpenSearch vector store — configuration walkthrough.
//!
//! Requires the `elasticsearch` feature:
//! `cargo run --example rag_elasticsearch --features elasticsearch`
//!
//! This example does not contact a server; it shows how to construct the store.

use langchainrust::{ElasticsearchConfig, ElasticsearchVectorStore};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = ElasticsearchConfig::new("http://localhost:9200", "lc-docs", 768);
    if let Ok(key) = std::env::var("ELASTICSEARCH_API_KEY") {
        config = config.with_api_key(key);
    } else if let (Ok(user), Ok(pass)) = (
        std::env::var("ELASTICSEARCH_USER"),
        std::env::var("ELASTICSEARCH_PASSWORD"),
    ) {
        config = config.with_basic_auth(user, pass);
    }

    let store = ElasticsearchVectorStore::new(config);
    println!(
        "Elasticsearch store ready: index={} dims={}",
        store.config().index,
        store.config().dims
    );
    println!("Next: store.add_documents(docs, embeddings), then store.similarity_search(&vec, 5).");
    Ok(())
}
