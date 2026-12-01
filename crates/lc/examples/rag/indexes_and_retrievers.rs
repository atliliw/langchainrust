//! B5–B7 example: alternative indexes, contextual headers, recursive and
//! ensemble retrievers. Fully offline (lexical scoring, no model calls).
//!
//! # Run
//! ```bash
//! cargo run --example rag_indexes_and_retrievers
//! ```

use std::sync::Arc;

use async_trait::async_trait;
use langchainrust::retrieval::{
    ContextualHeaderConfig, ContextualHeaderTransformer, DocumentResolver, EnsembleRetriever,
    HierarchicalNodeIndex, KeywordTableConfig, KeywordTableIndex, RecursiveRetriever,
    RetrieverError, RetrieverTrait, SummaryIndex, SummaryIndexConfig,
};
use langchainrust::{Document, SearchResult};

struct StaticRetriever {
    results: Vec<SearchResult>,
}

#[async_trait]
impl RetrieverTrait for StaticRetriever {
    async fn retrieve(&self, _query: &str, _k: usize) -> Result<Vec<Document>, RetrieverError> {
        Ok(self.results.iter().map(|r| r.document.clone()).collect())
    }

    async fn retrieve_with_scores(
        &self,
        _query: &str,
        _k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        Ok(self.results.clone())
    }

    async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
        Ok(())
    }
}

struct Children;

#[async_trait]
impl DocumentResolver for Children {
    async fn resolve(&self, document: &Document) -> Result<Vec<Document>, RetrieverError> {
        Ok(vec![Document::new(format!(
            "expanded: {}",
            document.content
        ))])
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let documents = vec![
        Document::new("rust ownership gives memory safety")
            .with_id("d1")
            .with_metadata("title", "Rust"),
        Document::new("python pandas handles tables").with_id("d2"),
    ];

    let summary = SummaryIndex::build(documents.clone(), SummaryIndexConfig::default());
    println!(
        "summary: {:?}",
        summary.search("memory safety", 1)[0].document.id
    );

    let keywords = KeywordTableIndex::build(documents.clone(), KeywordTableConfig::default());
    println!(
        "keyword: {:?}",
        keywords.search("pandas tables", 1)[0].document.id
    );

    let hierarchy = HierarchicalNodeIndex::build(documents.clone());
    println!(
        "hierarchy: {} nodes, top={:?}",
        hierarchy.nodes().len(),
        hierarchy.search("rust ownership", 1)[0].document.id
    );

    let transformer = ContextualHeaderTransformer::new(
        ContextualHeaderConfig::default().with_template("{title} | {section}"),
    );
    let with_header = transformer.transform(&documents[0]);
    println!("header: {:?}", with_header.content.lines().next());

    let root = Arc::new(StaticRetriever {
        results: vec![SearchResult {
            document: documents[0].clone(),
            score: 1.0,
        }],
    });
    let recursive = RecursiveRetriever::new(root, Arc::new(Children), 1);
    println!(
        "recursive: {:?}",
        recursive
            .retrieve("q", 1)
            .await?
            .iter()
            .map(|d| d.content.as_str())
            .collect::<Vec<_>>()
    );

    let left = Arc::new(StaticRetriever {
        results: vec![
            SearchResult {
                document: documents[0].clone(),
                score: 1.0,
            },
            SearchResult {
                document: documents[1].clone(),
                score: 0.5,
            },
        ],
    });
    let right = Arc::new(StaticRetriever {
        results: vec![SearchResult {
            document: documents[1].clone(),
            score: 1.0,
        }],
    });
    let ensemble = EnsembleRetriever::new(vec![(left, 1.0), (right, 1.0)]);
    println!(
        "ensemble: {:?}",
        ensemble
            .retrieve("q", 2)
            .await?
            .iter()
            .map(|d| d.id.clone())
            .collect::<Vec<_>>()
    );

    Ok(())
}
