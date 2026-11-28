// crates/lc-langgraph/src/compiled/visualize.rs
//! CompiledGraph visualization and serialization methods:
//! `visualize(format)` and the per-format `visualize_ascii` / `visualize_mermaid` /
//! `visualize_json`, plus `to_definition`.

use super::graph::CompiledGraph;
use crate::edge::GraphEdge;
use crate::persistence::{EdgeDefinition, GraphDefinition, NodeDefinition, NodeType};
use crate::state::StateSchema;

/// The rendering format for [`CompiledGraph::visualize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphFormat {
    /// Terminal-friendly ASCII box drawing.
    Ascii,
    /// Mermaid Down (editable in editors / rendered by GitHub, Notion…).
    Mermaid,
    /// The structural graph as serialized JSON.
    Json,
    /// Graphviz DOT (render with `dot -Tsvg`).
    Graphviz,
}

impl<S: StateSchema> CompiledGraph<S> {
    /// Renders the graph structure in the requested [`GraphFormat`].
    ///
    /// The single entry point for drawing a graph: unlike the per-format methods it always
    /// returns a `String`, so `Ascii`/`Mermaid`/`Json` stay interchangeable (the JSON variant
    /// serializes [`Self::visualize_json`]). See the per-format methods for the raw shapes.
    pub fn visualize(&self, format: GraphFormat) -> String {
        match format {
            GraphFormat::Ascii => self.visualize_ascii(),
            GraphFormat::Mermaid => self.visualize_mermaid(),
            GraphFormat::Json => self.visualize_json().to_string(),
            GraphFormat::Graphviz => self.visualize_graphviz(),
        }
    }

    /// Visualize the graph structure in ASCII format
    pub fn visualize_ascii(&self) -> String {
        let mut output = String::new();
        output.push_str("┌─────────────────────────────────────┐\n");
        output.push_str("│         LangGraph Structure         │\n");
        output.push_str("└─────────────────────────────────────┘\n\n");

        output.push_str(&format!("Entry Point: {}\n\n", self.entry_point));

        output.push_str("Nodes:\n");
        for name in self.nodes.keys() {
            output.push_str(&format!("  • {}\n", name));
        }

        output.push_str("\nEdges:\n");
        for edge in &self.edges {
            match edge {
                GraphEdge::Fixed { source, target } => {
                    output.push_str(&format!("  {} → {}\n", source, target));
                }
                GraphEdge::Conditional {
                    source,
                    router_name,
                    targets,
                    ..
                } => {
                    output.push_str(&format!("  {} → [{}]\n", source, router_name));
                    for (route, target) in targets {
                        output.push_str(&format!("    {} → {}\n", route, target));
                    }
                }
                GraphEdge::FanOut { source, targets } => {
                    output.push_str(&format!("  {} → [FanOut]\n", source));
                    for target in targets {
                        output.push_str(&format!("    → {}\n", target));
                    }
                }
                GraphEdge::FanIn { sources, target } => {
                    output.push_str(&format!("  [FanIn] → {}\n", target));
                    for source in sources {
                        output.push_str(&format!("    {} →\n", source));
                    }
                }
            }
        }

        if !self.conditional_routers.is_empty() {
            output.push_str("\nRouters:\n");
            for name in self.conditional_routers.keys() {
                output.push_str(&format!("  • {}\n", name));
            }
        }

        output.push_str(&format!("\nRecursion Limit: {}\n", self.recursion_limit));

        output
    }

    /// Visualize the graph structure in Mermaid format.
    ///
    /// Node ids are sanitized (Mermaid rejects `:` and other punctuation);
    /// labels keep the original name. Nodes backing a nested graph render as a
    /// `subgraph` block listing the nested nodes.
    pub fn visualize_mermaid(&self) -> String {
        let mut output = String::new();
        output.push_str("```mermaid\n");
        output.push_str("graph TD\n");

        output.push_str("  START[\"START\"]\n");
        output.push_str("  END[\"END\"]\n");

        for name in self.node_names() {
            let id = mermaid_id(&name);
            match self.nodes.get(&name).and_then(|node| node.subgraph_nodes()) {
                Some(children) => {
                    output.push_str(&format!(
                        "  subgraph {id}[\"{}\"]\n    direction TB\n",
                        mermaid_label(&name)
                    ));
                    for child in children {
                        output.push_str(&format!(
                            "    {}_{}[\"{}\"]\n",
                            id,
                            mermaid_id(&child),
                            mermaid_label(&child)
                        ));
                    }
                    output.push_str("  end\n");
                }
                None => output.push_str(&format!("  {id}[\"{}\"]\n", mermaid_label(&name))),
            }
        }

        for edge in &self.edges {
            match edge {
                GraphEdge::Fixed { source, target } => {
                    output.push_str(&format!(
                        "  {} --> {}\n",
                        mermaid_node(source),
                        mermaid_node(target)
                    ));
                }
                GraphEdge::Conditional {
                    source,
                    router_name,
                    targets,
                    default_target,
                } => {
                    for (route, target) in targets {
                        output.push_str(&format!(
                            "  {} -->|{}/{}| {}\n",
                            mermaid_node(source),
                            mermaid_label(router_name),
                            mermaid_label(route),
                            mermaid_node(target)
                        ));
                    }
                    if let Some(default) = default_target {
                        output.push_str(&format!(
                            "  {} -.->|default| {}\n",
                            mermaid_node(source),
                            mermaid_node(default)
                        ));
                    }
                }
                GraphEdge::FanOut { source, targets } => {
                    for target in targets {
                        output.push_str(&format!(
                            "  {} -->|fan-out| {}\n",
                            mermaid_node(source),
                            mermaid_node(target)
                        ));
                    }
                }
                GraphEdge::FanIn { sources, target } => {
                    for source in sources {
                        output.push_str(&format!(
                            "  {} -->|fan-in| {}\n",
                            mermaid_node(source),
                            mermaid_node(target)
                        ));
                    }
                }
            }
        }

        output.push_str("```\n");
        output
    }

    /// Visualize the graph structure as Graphviz DOT.
    ///
    /// Conditional edges carry the router/route as an edge label, fan-out and
    /// fan-in edges are styled, and nested graphs render as a `cluster`.
    pub fn visualize_graphviz(&self) -> String {
        let mut output = String::new();
        output.push_str("digraph G {\n");
        output.push_str("  rankdir=TD;\n");
        output.push_str("  node [fontname=\"Helvetica\"];\n");
        output.push_str("  START [label=\"START\", shape=ellipse];\n");
        output.push_str("  END [label=\"END\", shape=ellipse];\n");

        for name in self.node_names() {
            match self.nodes.get(&name).and_then(|node| node.subgraph_nodes()) {
                Some(children) => {
                    output.push_str(&format!(
                        "  subgraph cluster_{} {{\n    label=\"{}\";\n",
                        dot_id(&name),
                        dot_label(&name)
                    ));
                    for child in children {
                        output.push_str(&format!(
                            "    \"{}::{}\" [label=\"{}\"];\n",
                            dot_label(&name),
                            dot_label(&child),
                            dot_label(&child)
                        ));
                    }
                    output.push_str("  }\n");
                }
                None => output.push_str(&format!(
                    "  \"{}\" [label=\"{}\"];\n",
                    dot_label(&name),
                    dot_label(&name)
                )),
            }
        }

        for edge in &self.edges {
            match edge {
                GraphEdge::Fixed { source, target } => {
                    output.push_str(&format!(
                        "  \"{}\" -> \"{}\";\n",
                        dot_label(source),
                        dot_label(target)
                    ));
                }
                GraphEdge::Conditional {
                    source,
                    router_name,
                    targets,
                    default_target,
                } => {
                    for (route, target) in targets {
                        output.push_str(&format!(
                            "  \"{}\" -> \"{}\" [label=\"{}/{}\"];\n",
                            dot_label(source),
                            dot_label(target),
                            dot_label(router_name),
                            dot_label(route)
                        ));
                    }
                    if let Some(default) = default_target {
                        output.push_str(&format!(
                            "  \"{}\" -> \"{}\" [label=\"default\", style=dashed];\n",
                            dot_label(source),
                            dot_label(default)
                        ));
                    }
                }
                GraphEdge::FanOut { source, targets } => {
                    for target in targets {
                        output.push_str(&format!(
                            "  \"{}\" -> \"{}\" [label=\"fan-out\"];\n",
                            dot_label(source),
                            dot_label(target)
                        ));
                    }
                }
                GraphEdge::FanIn { sources, target } => {
                    for source in sources {
                        output.push_str(&format!(
                            "  \"{}\" -> \"{}\" [label=\"fan-in\", style=dotted];\n",
                            dot_label(source),
                            dot_label(target)
                        ));
                    }
                }
            }
        }

        output.push_str("}\n");
        output
    }

    /// Visualize the graph structure as JSON
    pub fn visualize_json(&self) -> serde_json::Value {
        let nodes: Vec<String> = self.nodes.keys().cloned().collect();

        let edges: Vec<serde_json::Value> = self
            .edges
            .iter()
            .map(|edge| match edge {
                GraphEdge::Fixed { source, target } => {
                    serde_json::json!({
                        "type": "fixed",
                        "source": source,
                        "target": target
                    })
                }
                GraphEdge::Conditional {
                    source,
                    router_name,
                    targets,
                    default_target,
                } => {
                    serde_json::json!({
                        "type": "conditional",
                        "source": source,
                        "router": router_name,
                        "targets": targets,
                        "default": default_target
                    })
                }
                GraphEdge::FanOut { source, targets } => {
                    serde_json::json!({
                        "type": "fanout",
                        "source": source,
                        "targets": targets
                    })
                }
                GraphEdge::FanIn { sources, target } => {
                    serde_json::json!({
                        "type": "fanin",
                        "sources": sources,
                        "target": target
                    })
                }
            })
            .collect();

        let routers: Vec<String> = self.conditional_routers.keys().cloned().collect();

        serde_json::json!({
            "entry_point": self.entry_point,
            "nodes": nodes,
            "edges": edges,
            "routers": routers,
            "recursion_limit": self.recursion_limit
        })
    }

    /// Convert the graph into a portable [`GraphDefinition`].
    pub fn to_definition(&self) -> GraphDefinition {
        let mut definition = GraphDefinition::new(self.entry_point.clone())
            .with_recursion_limit(self.recursion_limit);

        for node_name in self.nodes.keys() {
            definition.add_node(NodeDefinition {
                name: node_name.clone(),
                node_type: NodeType::Sync,
                config: serde_json::json!({}),
            });
        }

        for edge in &self.edges {
            let edge_def = match edge {
                GraphEdge::Fixed { source, target } => {
                    EdgeDefinition::fixed(source.clone(), target.clone())
                }
                GraphEdge::Conditional {
                    source,
                    router_name,
                    targets,
                    default_target,
                } => EdgeDefinition::conditional(
                    source.clone(),
                    router_name.clone(),
                    targets.clone(),
                    default_target.clone(),
                ),
                GraphEdge::FanOut { source, targets } => {
                    EdgeDefinition::fan_out(source.clone(), targets.clone())
                }
                GraphEdge::FanIn { sources, target } => {
                    EdgeDefinition::fan_in(sources.clone(), target.clone())
                }
            };
            definition.add_edge(edge_def);
        }

        definition
    }
}

/// Mermaid-safe node id: alphanumerics and `_` survive; everything else becomes `_`.
fn mermaid_id(name: &str) -> String {
    let mut id = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            id.push(ch);
        } else {
            id.push('_');
        }
    }
    if id.is_empty() {
        "node".to_string()
    } else if id.chars().next().is_some_and(|ch| ch.is_ascii_digit()) {
        format!("n_{id}")
    } else {
        id
    }
}

/// Mermaid node reference: START/END stay literal, everything else is sanitized.
fn mermaid_node(name: &str) -> String {
    match name {
        crate::START => "START".to_string(),
        crate::END => "END".to_string(),
        other => mermaid_id(other),
    }
}

/// Escape a Mermaid label so it cannot terminate the quoted node text.
fn mermaid_label(label: &str) -> String {
    label.replace('"', "'").replace('\\', "/")
}

/// Graphviz cluster id.
fn dot_id(name: &str) -> String {
    mermaid_id(name)
}

/// Escape a Graphviz quoted label.
fn dot_label(label: &str) -> String {
    label.replace('\\', "\\\\").replace('"', "\\\"")
}
