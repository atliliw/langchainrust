// lc-agents/src/deep_research/types.rs
//! Public data types (citation / report) and the gap→query parser.

use super::planner;

/// A citation referencing a source used in the research report.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Citation {
    /// 1-based citation index used in the report body (e.g. \[1\]).
    pub index: usize,
    /// Human-readable source title or description.
    pub source: String,
    /// Optional URL for the source.
    pub url: Option<String>,
    /// Short snippet quoted or paraphrased from the source.
    pub snippet: String,
}

/// The final output of a deep research run.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ResearchReport {
    /// The full report in markdown format with inline citation markers.
    pub markdown: String,
    /// Ordered list of citations referenced in the report.
    pub citations: Vec<Citation>,
    /// Sub-topics that were investigated.
    pub subtopics: Vec<String>,
    /// Number of research rounds completed.
    pub rounds_completed: usize,
}

/// Parses the LLM output for gap→query mapping into a flat list of queries.
///
/// Expected format: `[{"gap": "...", "queries": ["q1", "q2"]}, ...]`
///
/// Validates that every gap in the input list has at least one corresponding
/// usable query. A mapping whose `queries` array is empty or contains only
/// blank strings does not cover its gap. If a gap has no usable queries, a
/// warning is logged and a fallback query is generated from the gap text
/// itself, so the gap is still researched.
pub(crate) fn parse_gap_queries(
    content: &str,
    original_gaps: &[String],
) -> Result<Vec<String>, super::ResearchError> {
    #[derive(serde::Deserialize)]
    struct GapMapping {
        gap: String,
        queries: Vec<String>,
    }

    let json_str = planner::extract_json(content);
    let mappings: Vec<GapMapping> = serde_json::from_str(&json_str).map_err(|e| {
        let preview: String = content.chars().take(200).collect();
        super::ResearchError::Llm(format!(
            "failed to parse gap→query mapping: {} | raw: {}",
            e, preview
        ))
    })?;

    // Collect all queries, ensuring each original gap is covered.
    let mut all_queries: Vec<String> = Vec::new();
    let mut covered_gaps: std::collections::HashSet<usize> = std::collections::HashSet::new();

    for mapping in &mappings {
        // FA-114: only usable (non-blank after trimming) queries count. A
        // mapping whose `queries` array is empty or all-blank must not mark its
        // gap covered, otherwise the fallback query is never generated and the
        // gap is silently skipped.
        let usable_queries: Vec<String> = mapping
            .queries
            .iter()
            .map(|q| q.trim())
            .filter(|q| !q.is_empty())
            .map(|q| q.to_string())
            .collect();

        if usable_queries.is_empty() {
            continue;
        }

        // Check if this mapping corresponds to any original gap (fuzzy match by substring)
        for (i, gap) in original_gaps.iter().enumerate() {
            if !covered_gaps.contains(&i)
                && (mapping.gap.contains(gap.as_str()) || gap.contains(mapping.gap.as_str()))
            {
                covered_gaps.insert(i);
            }
        }
        all_queries.extend(usable_queries);
    }

    // For any uncovered gap, generate a fallback query from the gap text itself.
    for (i, gap) in original_gaps.iter().enumerate() {
        if !covered_gaps.contains(&i) {
            let fallback = gap.trim();
            if fallback.is_empty() {
                log::warn!("Deep Research: skipping empty gap with no follow-up queries");
                continue;
            }
            log::warn!(
                "Deep Research: gap '{}' has no follow-up queries, using gap as query",
                fallback
            );
            all_queries.push(fallback.to_string());
        }
    }

    Ok(all_queries)
}
