// crates/lc-langgraph/src/compiled/validate.rs
//! CompiledGraph validation methods: validate, validate_duplicate_edges,
//! validate_unreachable_nodes, validate_cycles, and helper graph-traversal methods

use super::graph::CompiledGraph;
use crate::edge::GraphEdge;
use crate::errors::{GraphError, GraphResult};
use crate::state::StateSchema;
use crate::{END, START};

impl<S: StateSchema> CompiledGraph<S> {
    /// Validate the graph structure: node references, duplicate edges,
    /// unreachable nodes, and cycles with no path to `END`.
    pub fn validate(&self) -> GraphResult<()> {
        for edge in &self.edges {
            match edge {
                GraphEdge::Fixed { source, target } => {
                    if source != START && !self.nodes.contains_key(source) {
                        return Err(GraphError::ValidationError(format!(
                            "Source node '{}' not found",
                            source
                        )));
                    }
                    if target != END && !self.nodes.contains_key(target) {
                        return Err(GraphError::ValidationError(format!(
                            "Target node '{}' not found",
                            target
                        )));
                    }
                    if target == START {
                        return Err(GraphError::ValidationError(
                            "Edge cannot target START node".to_string(),
                        ));
                    }
                }
                GraphEdge::Conditional {
                    source,
                    router_name,
                    targets,
                    default_target,
                } => {
                    if source != START && !self.nodes.contains_key(source) {
                        return Err(GraphError::ValidationError(format!(
                            "Source node '{}' not found",
                            source
                        )));
                    }
                    if !self.conditional_routers.contains_key(router_name) {
                        return Err(GraphError::ValidationError(format!(
                            "Router '{}' not found",
                            router_name
                        )));
                    }
                    for (route, target) in targets {
                        if target != END && !self.nodes.contains_key(target) {
                            return Err(GraphError::ValidationError(format!(
                                "Target '{}' for route '{}' not found",
                                target, route
                            )));
                        }
                        if target == START {
                            return Err(GraphError::ValidationError(
                                "Conditional edge cannot target START node".to_string(),
                            ));
                        }
                    }
                    if let Some(default) = default_target {
                        if default != END && !self.nodes.contains_key(default) {
                            return Err(GraphError::ValidationError(format!(
                                "Default target '{}' not found",
                                default
                            )));
                        }
                    }
                }
                GraphEdge::FanOut { source, targets } => {
                    if source != START && !self.nodes.contains_key(source) {
                        return Err(GraphError::ValidationError(format!(
                            "FanOut source node '{}' not found",
                            source
                        )));
                    }
                    for target in targets {
                        if target != END && !self.nodes.contains_key(target) {
                            return Err(GraphError::ValidationError(format!(
                                "FanOut target node '{}' not found",
                                target
                            )));
                        }
                    }
                }
                GraphEdge::FanIn { sources, target } => {
                    for source in sources {
                        if source != START && !self.nodes.contains_key(source) {
                            return Err(GraphError::ValidationError(format!(
                                "FanIn source node '{}' not found",
                                source
                            )));
                        }
                    }
                    if target != END && !self.nodes.contains_key(target) {
                        return Err(GraphError::ValidationError(format!(
                            "FanIn target node '{}' not found",
                            target
                        )));
                    }
                }
            }
        }

        for (source, (router, join)) in &self.send_routes {
            if !self.nodes.contains_key(source) {
                return Err(GraphError::ValidationError(format!(
                    "Send source node '{}' not found",
                    source
                )));
            }
            if join != END && !self.nodes.contains_key(join) {
                return Err(GraphError::ValidationError(format!(
                    "Send join node '{}' not found",
                    join
                )));
            }
            for target in router.declared_targets() {
                if target != END && !self.nodes.contains_key(&target) {
                    return Err(GraphError::ValidationError(format!(
                        "Send target node '{}' not found",
                        target
                    )));
                }
            }
        }

        self.validate_duplicate_edges()?;
        self.validate_unreachable_nodes()?;
        self.validate_cycles()?;

        Ok(())
    }

    fn validate_duplicate_edges(&self) -> GraphResult<()> {
        let mut seen_fixed: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();

        for edge in &self.edges {
            if let GraphEdge::Fixed { source, target } = edge {
                let key = (source.clone(), target.clone());
                if seen_fixed.contains(&key) {
                    return Err(GraphError::DuplicateEdgeError(format!(
                        "Duplicate edge: {} -> {}",
                        source, target
                    )));
                }
                seen_fixed.insert(key);
            }
        }
        Ok(())
    }

    fn validate_unreachable_nodes(&self) -> GraphResult<()> {
        let reachable = self.compute_reachable_nodes();

        for node_name in self.nodes.keys() {
            if !reachable.contains(node_name) {
                return Err(GraphError::OrphanNodeError(format!(
                    "Unreachable node: {}",
                    node_name
                )));
            }
        }
        Ok(())
    }

    fn compute_reachable_nodes(&self) -> std::collections::HashSet<String> {
        let mut reachable: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut to_visit: Vec<String> = vec![self.entry_point.clone()];

        while let Some(current) = to_visit.pop() {
            if reachable.contains(&current) || current == END {
                continue;
            }
            reachable.insert(current.clone());

            for edge in &self.edges {
                // 0.22.0 H-A10 fix: FanIn edges carry multiple sources, so
                // `edge.source()` (constant `"__fanin__"`) never matches a
                // node name and a standard fan-out+fan-in topology was
                // rejected as "Unreachable node". Handle FanIn on every pass:
                // its target is reachable once all of its sources are.
                if let GraphEdge::FanIn { sources, target } = edge {
                    if sources.iter().all(|s| reachable.contains(s))
                        && !reachable.contains(target)
                        && target != END
                    {
                        to_visit.push(target.clone());
                    }
                    continue;
                }
                if edge.source() == current {
                    match edge {
                        GraphEdge::Fixed { target, .. } => {
                            if !reachable.contains(target) && target != END {
                                to_visit.push(target.clone());
                            }
                        }
                        GraphEdge::Conditional {
                            targets,
                            default_target,
                            ..
                        } => {
                            for target in targets.values() {
                                if !reachable.contains(target) && target != END {
                                    to_visit.push(target.clone());
                                }
                            }
                            if let Some(default) = default_target {
                                if !reachable.contains(default) && default != END {
                                    to_visit.push(default.clone());
                                }
                            }
                        }
                        GraphEdge::FanOut { targets, .. } => {
                            for target in targets {
                                if !reachable.contains(target) && target != END {
                                    to_visit.push(target.clone());
                                }
                            }
                        }
                        GraphEdge::FanIn { .. } => {}
                    }
                }
            }

            // C3: a Send source reaches its join node and every statically
            // declared dispatch target even though no edge expresses them.
            if let Some((router, join)) = self.send_routes.get(&current) {
                if join != END && !reachable.contains(join) {
                    to_visit.push(join.clone());
                }
                for target in router.declared_targets() {
                    if target != END && !reachable.contains(&target) {
                        to_visit.push(target);
                    }
                }
            }
        }
        reachable
    }

    fn validate_cycles(&self) -> GraphResult<()> {
        let reachable = self.compute_reachable_nodes();
        let end_reachable = self.compute_end_reachable_nodes();

        for node in &reachable {
            if !end_reachable.contains(node) {
                return Err(GraphError::InfiniteCycleError(format!(
                    "Node '{}' in cycle with no path to END",
                    node
                )));
            }
        }
        Ok(())
    }

    fn compute_end_reachable_nodes(&self) -> std::collections::HashSet<String> {
        let mut end_reachable: std::collections::HashSet<String> = std::collections::HashSet::new();
        end_reachable.insert(END.to_string());

        let mut changed = true;
        while changed {
            changed = false;
            for edge in &self.edges {
                match edge {
                    GraphEdge::Fixed { source, target } => {
                        if end_reachable.contains(target) && !end_reachable.contains(source) {
                            end_reachable.insert(source.clone());
                            changed = true;
                        }
                    }
                    GraphEdge::Conditional {
                        source,
                        targets,
                        default_target,
                        ..
                    } => {
                        let any_target_reaches_end =
                            targets.values().any(|t| end_reachable.contains(t))
                                || default_target
                                    .as_ref()
                                    .is_some_and(|d| end_reachable.contains(d));
                        if any_target_reaches_end && !end_reachable.contains(source) {
                            end_reachable.insert(source.clone());
                            changed = true;
                        }
                    }
                    GraphEdge::FanOut { source, targets } => {
                        let all_targets_reach_end =
                            targets.iter().all(|t| end_reachable.contains(t));
                        if all_targets_reach_end && !end_reachable.contains(source) {
                            end_reachable.insert(source.clone());
                            changed = true;
                        }
                    }
                    GraphEdge::FanIn { sources, target } => {
                        if end_reachable.contains(target) {
                            for source in sources {
                                if !end_reachable.contains(source) {
                                    end_reachable.insert(source.clone());
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }

            // C3: a Send source reaches END when its join does (or any declared
            // target does). Dispatch targets themselves reach END through the
            // join — they have no ordinary outgoing edge.
            for (source, (router, join)) in &self.send_routes {
                let join_reaches = join == END || end_reachable.contains(join);
                let declared = router.declared_targets();
                let declared_reaches = declared.is_empty()
                    || declared
                        .iter()
                        .any(|target| target == END || end_reachable.contains(target));
                if join_reaches {
                    for target in &declared {
                        if target != END && !end_reachable.contains(target) {
                            end_reachable.insert(target.clone());
                            changed = true;
                        }
                    }
                }
                if (join_reaches || declared_reaches) && !end_reachable.contains(source) {
                    end_reachable.insert(source.clone());
                    changed = true;
                }
            }
        }
        end_reachable
    }
}
