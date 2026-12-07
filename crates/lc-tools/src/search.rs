// lc-tools/src/search.rs
//! DuckDuckGo search tool
//!
//! Performs web searches via the DuckDuckGo Instant Answer API.
//! No API key needed, free to use.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use lc_core::tools::{BaseTool, Tool, ToolError};

/// Search tool input
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchInput {
    /// The search query
    pub query: String,
    /// Number of results to return (default: 5)
    pub top_k: Option<usize>,
}

/// Search tool output
#[derive(Debug, Serialize)]
pub struct SearchOutput {
    /// The query
    pub query: String,
    /// The result list
    pub results: Vec<SearchResult>,
    /// Number of results
    pub total: usize,
    /// Abstract text, if any
    pub abstract_text: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SearchResult {
    /// Title
    pub title: String,
    /// Snippet
    pub snippet: String,
    /// URL
    pub url: String,
}

/// DuckDuckGo web search tool
///
/// Searches using DuckDuckGo's Instant Answer API, no API key required.
pub struct DuckDuckGoSearchTool {
    client: reqwest::Client,
}

impl DuckDuckGoSearchTool {
    /// Creates a DuckDuckGo search tool.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(15))
                .user_agent("LangChainRust/0.1 (Search Tool)")
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
        }
    }
}

impl Default for DuckDuckGoSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for DuckDuckGoSearchTool {
    type Input = SearchInput;
    type Output = SearchOutput;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        if input.query.trim().is_empty() {
            return Err(ToolError::InvalidInput(
                "search query must not be empty".to_string(),
            ));
        }

        let top_k = input.top_k.unwrap_or(5);
        let url = format!(
            "https://api.duckduckgo.com/?q={}&format=json&no_html=1",
            urlencoding(&input.query)
        );

        let response = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| ToolError::ExecutionFailed(format!("search request failed: {}", e)))?;

        let body: serde_json::Value = response.json().await.map_err(|e| {
            ToolError::ExecutionFailed(format!("failed to parse search results: {}", e))
        })?;

        let (results, abstract_text) = parse_instant_answer(&body, &input.query, top_k);

        Ok(SearchOutput {
            query: input.query,
            total: results.len(),
            results,
            abstract_text,
        })
    }
}

/// Builds the result list from a DuckDuckGo Instant Answer response.
///
/// `top_k` is a hard maximum for the caller-requested number of results: the
/// topic loops stop at the limit and the abstract fallback only runs when the
/// topic list is empty and the limit is nonzero. In particular `top_k == 0`
/// yields no results at all instead of the previous one-result abstract (FA-124).
fn parse_instant_answer(
    body: &serde_json::Value,
    query: &str,
    top_k: usize,
) -> (Vec<SearchResult>, Option<String>) {
    let abstract_text = body["AbstractText"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());

    let mut results = Vec::new();
    if top_k > 0 {
        if let Some(topics) = body["RelatedTopics"].as_array() {
            for topic in topics.iter() {
                if results.len() >= top_k {
                    break;
                }
                if let Some(text) = topic["Text"].as_str() {
                    let title = topic["FirstURL"]
                        .as_str()
                        .map(|u| u.rsplit('/').next().unwrap_or(u).replace('_', " "))
                        .unwrap_or_default();
                    let url = topic["FirstURL"].as_str().unwrap_or("");
                    results.push(SearchResult {
                        title,
                        snippet: text.to_string(),
                        url: url.to_string(),
                    });
                }
                if let Some(nested) = topic["Topics"].as_array() {
                    for nt in nested.iter() {
                        if results.len() >= top_k {
                            break;
                        }
                        if let Some(text) = nt["Text"].as_str() {
                            let title = nt["FirstURL"]
                                .as_str()
                                .map(|u| u.rsplit('/').next().unwrap_or(u).replace('_', " "))
                                .unwrap_or_default();
                            let url = nt["FirstURL"].as_str().unwrap_or("");
                            results.push(SearchResult {
                                title,
                                snippet: text.to_string(),
                                url: url.to_string(),
                            });
                        }
                    }
                }
            }
        }

        // Keep the original fallback scope (only when the topic list yielded nothing) and
        // additionally respect the requested maximum: `top_k == 0` means "no results",
        // not "one abstract result" (FA-124).
        if results.is_empty() && top_k > 0 {
            if let Some(ref abstract_text) = abstract_text {
                let source_url = body["AbstractURL"].as_str().unwrap_or("");
                results.push(SearchResult {
                    title: query.to_string(),
                    snippet: abstract_text.clone(),
                    url: source_url.to_string(),
                });
            }
        }
    }

    (results, abstract_text)
}

/// URL encoding (using the urlencoding crate for complete encoding)
fn urlencoding(s: &str) -> String {
    urlencoding::encode(s).to_string()
}

#[async_trait]
impl BaseTool for DuckDuckGoSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn description(&self) -> &str {
        "网页搜索工具。使用 DuckDuckGo 搜索引擎搜索网络信息，无需 API Key。

参数:
- query: 搜索关键词
- top_k: 返回结果数量（默认 5）

示例:
- {\"query\": \"Rust programming language\", \"top_k\": 3}"
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: SearchInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {}", e)))?;

        let output = self.invoke(parsed).await?;

        let mut text = format!("搜索结果 (查询: {})\n\n", output.query);

        if let Some(ref abstract_text) = output.abstract_text {
            text.push_str(&format!("摘要: {}\n\n", abstract_text));
        }

        for (i, result) in output.results.iter().enumerate() {
            text.push_str(&format!("{}. {}\n", i + 1, result.title));
            text.push_str(&format!("   {}\n", result.snippet));
            text.push_str(&format!("   URL: {}\n\n", result.url));
        }

        if output.results.is_empty() {
            text.push_str("未找到相关结果");
        } else {
            text.push_str(&format!("共 {} 条结果", output.total));
        }

        Ok(text)
    }

    fn args_schema(&self) -> Option<serde_json::Value> {
        use schemars::schema_for;
        serde_json::to_value(schema_for!(SearchInput)).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_search_tool_properties() {
        let tool = DuckDuckGoSearchTool::new();
        assert_eq!(tool.name(), "web_search");
        assert!(tool.description().contains("DuckDuckGo"));
        assert!(BaseTool::args_schema(&tool).is_some());
    }

    #[tokio::test]
    async fn test_search_empty_query() {
        let tool = DuckDuckGoSearchTool::new();
        let result = tool.run(r#"{"query": ""}"#.to_string()).await;
        assert!(result.is_err());
    }

    #[test]
    fn search_zero_limit_returns_no_abstract_result() {
        // FA-124: a nonempty instant answer must not bypass top_k == 0.
        let body = serde_json::json!({
            "AbstractText": "Rust is a systems programming language.",
            "AbstractURL": "https://example.com/rust",
            "RelatedTopics": [{"Text": "topic", "FirstURL": "https://example.com/topic"}]
        });
        let (results, abstract_text) = parse_instant_answer(&body, "rust", 0);
        assert!(results.is_empty());
        assert_eq!(
            abstract_text.as_deref(),
            Some("Rust is a systems programming language.")
        );
    }

    #[test]
    fn search_abstract_fallback_obeys_the_requested_maximum() {
        let body = serde_json::json!({
            "AbstractText": "abstract",
            "AbstractURL": "https://example.com/abstract"
        });

        let (results, _) = parse_instant_answer(&body, "query", 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].snippet, "abstract");

        // One related topic already fills the single-result budget; the abstract must not
        // push the output past the requested maximum.
        let body = serde_json::json!({
            "AbstractText": "abstract",
            "AbstractURL": "https://example.com/abstract",
            "RelatedTopics": [{"Text": "topic", "FirstURL": "https://example.com/topic"}]
        });
        let (results, _) = parse_instant_answer(&body, "query", 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].snippet, "topic");
    }
}
