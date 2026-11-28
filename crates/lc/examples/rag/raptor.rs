//! RAPTOR example — recursive clustering + summarization over chunks.
//!
//! Eight chunks are clustered by lexical similarity and summarized level by
//! level. Retrieval is shown in both modes:
//!
//! - `Collapsed` scores leaves and summaries together;
//! - `TreeTraversal` descends the best summaries and returns the matched leaf
//!   plus the summary above it.
//!
//! Fully offline: the summarizer is a deterministic mock.
//!
//! # Run
//! ```bash
//! cargo run --example rag_raptor
//! ```

use async_trait::async_trait;
use langchainrust::retrieval::{
    RaptorConfig, RaptorIndex, RaptorRetriever, RaptorSearchMode, RaptorSummarizer, RetrieverError,
};
use langchainrust::{Document, RAPTOR_SUMMARY_METADATA_KEY};
use std::sync::Arc;

/// Deterministic offline summarizer: joins the children it was given.
struct MockSummarizer;

#[async_trait]
impl RaptorSummarizer for MockSummarizer {
    async fn summarize(&self, texts: &[String], level: usize) -> Result<String, RetrieverError> {
        Ok(format!("level{level} summary: {}", texts.join(" | ")))
    }
}

fn corpus() -> Vec<Document> {
    [
        "rust ownership gives memory safety without a garbage collector",
        "rust borrow checker enforces lifetimes at compile time",
        "rust async runtime tokio drives futures and tasks",
        "rust traits provide zero cost abstraction",
        "python pandas dataframe handles tabular data analysis",
        "python scikit learn provides machine learning models",
        "python django is a web framework for servers",
        "python flask builds small web services",
    ]
    .iter()
    .enumerate()
    .map(|(index, text)| Document::new(*text).with_id(format!("doc-{index}")))
    .collect()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== RAPTOR example ===\n");

    let index = Arc::new(
        RaptorIndex::build(&corpus(), Arc::new(MockSummarizer), RaptorConfig::new(4, 3)).await?,
    );

    println!(
        "tree: {} nodes, {} leaves, {} levels, {} root(s)",
        index.nodes().len(),
        index.leaves().count(),
        index.level_count(),
        index.roots().len()
    );
    for node in index.nodes() {
        let kind = if node.is_summary { "summary" } else { "leaf" };
        println!(
            "  #{} level={} parent={:?} children={:?} {kind}",
            node.id, node.level, node.parent, node.children
        );
    }

    let query = "rust ownership memory";
    println!("\nquery: {query}");

    let collapsed = RaptorRetriever::new(index.clone());
    println!("\ncollapsed mode:");
    for (rank, result) in collapsed.search_with_scores(query, 5).iter().enumerate() {
        let kind = if result.document.metadata[RAPTOR_SUMMARY_METADATA_KEY]
            .as_bool()
            .unwrap_or(false)
        {
            "summary"
        } else {
            "leaf"
        };
        println!(
            "  {}. [{kind}] score={:.3} {}",
            rank + 1,
            result.score,
            result.document.content.replace('\n', " ")
        );
    }

    let traversal =
        RaptorRetriever::new(index).with_mode(RaptorSearchMode::TreeTraversal { beam: 2 });
    println!("\ntree traversal mode (leaves + ancestor summaries):");
    for (rank, result) in traversal.search_with_scores(query, 2).iter().enumerate() {
        let kind = if result.document.metadata[RAPTOR_SUMMARY_METADATA_KEY]
            .as_bool()
            .unwrap_or(false)
        {
            "summary"
        } else {
            "leaf"
        };
        println!(
            "  {}. [{kind}] score={:.3} {}",
            rank + 1,
            result.score,
            result.document.content.replace('\n', " ")
        );
    }

    Ok(())
}
