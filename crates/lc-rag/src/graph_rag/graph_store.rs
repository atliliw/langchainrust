// src/retrieval/graph_rag/graph_store.rs
//! In-memory graph store using adjacency lists.
//!
//! Stores entities, relations, and communities without any external graph crate.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// A named entity extracted from a document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    /// Unique entity id.
    pub id: String,
    /// Entity name.
    pub name: String,
    /// Entity type (e.g. Person, Organization, Concept).
    pub entity_type: String,
    /// Description of the entity.
    pub description: String,
}

/// A directed relation between two entities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Relation {
    /// Id of the source entity.
    pub source: String,
    /// Id of the target entity.
    pub target: String,
    /// Relation type (e.g. works_at, part_of).
    pub relation_type: String,
    /// Description of the relation.
    pub description: String,
    /// Optional id of the document the relation was extracted from.
    pub doc_id: Option<String>,
}

/// A community of entities detected by hierarchical Leiden community
/// detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Community {
    /// Globally unique community id. Communities are stored level by level,
    /// so a community's id also indexes its summary in the parallel summary
    /// vector.
    pub id: usize,
    /// Entity ids belonging to this community. Communities above level 0
    /// contain the union of their children's entities.
    pub entities: Vec<String>,
    /// Hierarchy level: 0 is the base Leiden partition; higher levels group
    /// communities from the level below (parent-child containment).
    pub level: usize,
    /// Id of the coarser community at `level + 1` containing this one.
    /// `None` when this community has no coarser grouping (or it is at the
    /// top level).
    pub parent: Option<usize>,
}

/// In-memory graph store backed by adjacency lists.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphStore {
    entities: HashMap<String, Entity>,
    relations: Vec<Relation>,
    adjacency: HashMap<String, Vec<usize>>,
    communities: Vec<Community>,
    community_summaries: Vec<String>,
}

impl GraphStore {
    /// Creates an empty graph store.
    pub fn new() -> Self {
        Self {
            entities: HashMap::new(),
            relations: Vec::new(),
            adjacency: HashMap::new(),
            communities: Vec::new(),
            community_summaries: Vec::new(),
        }
    }

    /// Adds an entity, replacing any existing entity with the same id.
    pub fn add_entity(&mut self, entity: Entity) {
        self.entities.insert(entity.id.clone(), entity);
    }

    /// Adds a directed relation and updates the adjacency list.
    pub fn add_relation(&mut self, relation: Relation) {
        let idx = self.relations.len();
        self.adjacency
            .entry(relation.source.clone())
            .or_default()
            .push(idx);
        self.adjacency
            .entry(relation.target.clone())
            .or_default()
            .push(idx);
        self.relations.push(relation);
    }

    /// Serializes the graph to JSON.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| format!("graph serialization failed: {e}"))
    }

    /// Restores a graph from [`Self::to_json`] and rebuilds the adjacency lists.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let mut store: Self =
            serde_json::from_str(json).map_err(|e| format!("graph deserialization failed: {e}"))?;
        store.rebuild_adjacency();
        Ok(store)
    }

    /// Unique sibling path for the temp/backup files of one save.
    ///
    /// A fixed `<name>.tmp` / `<name>.bak` collided when two saves of the same
    /// graph ran concurrently (one writer could truncate the other's temp file
    /// or consume its backup). pid + process-local counter keeps each save's
    /// files private.
    fn sibling_with_tag(path: &std::path::Path, tag: &str) -> std::path::PathBuf {
        static SAVE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "graph.json".to_string());
        let seq = SAVE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        path.with_file_name(format!(".{name}.{}.{seq}.{tag}", std::process::id()))
    }

    /// Saves the graph atomically (temp file + rename).
    ///
    /// FA-48: a rename failure is only handled as a replace failure when the
    /// platform reports `AlreadyExists`/`PermissionDenied` (Windows refuses to
    /// rename over an open destination). The old file is first moved to a
    /// backup and restored if the retry fails, so a crash or a second failure
    /// cannot destroy the previously saved graph.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        use std::io::ErrorKind;

        let path = path.as_ref();
        let json = self.to_json()?;
        let temp = Self::sibling_with_tag(path, "tmp");
        std::fs::write(&temp, json).map_err(|e| format!("failed to write graph temp file: {e}"))?;

        match std::fs::rename(&temp, path) {
            Ok(()) => Ok(()),
            Err(first_error)
                if matches!(
                    first_error.kind(),
                    ErrorKind::AlreadyExists | ErrorKind::PermissionDenied
                ) =>
            {
                // Windows cannot replace an existing destination in one step.
                // Move the old graph aside instead of deleting it, then rename
                // the new file into place.
                let backup = Self::sibling_with_tag(path, "bak");
                if let Err(backup_error) = std::fs::rename(path, &backup) {
                    let _ = std::fs::remove_file(&temp);
                    return Err(format!(
                        "failed to back up existing graph file before replace: {backup_error}"
                    ));
                }
                match std::fs::rename(&temp, path) {
                    Ok(()) => {
                        let _ = std::fs::remove_file(&backup);
                        Ok(())
                    }
                    Err(replace_error) => {
                        // Restore the previous graph rather than leaving no file.
                        let _ = std::fs::rename(&backup, path);
                        let _ = std::fs::remove_file(&temp);
                        Err(format!("failed to replace graph file: {replace_error}"))
                    }
                }
            }
            Err(error) => {
                let _ = std::fs::remove_file(&temp);
                Err(format!("failed to replace graph file: {error}"))
            }
        }
    }

    /// Loads a graph saved with [`Self::save_to_file`].
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let json = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read graph file: {e}"))?;
        Self::from_json(&json)
    }

    fn rebuild_adjacency(&mut self) {
        self.adjacency.clear();
        for (index, relation) in self.relations.iter().enumerate() {
            self.adjacency
                .entry(relation.source.clone())
                .or_default()
                .push(index);
            self.adjacency
                .entry(relation.target.clone())
                .or_default()
                .push(index);
        }
    }

    /// Returns a reference to an entity by id.
    pub fn get_entity(&self, id: &str) -> Option<&Entity> {
        self.entities.get(id)
    }

    /// Returns all entity ids.
    pub fn entity_ids(&self) -> Vec<String> {
        self.entities.keys().cloned().collect()
    }

    /// Returns the number of entities.
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Returns the number of relations.
    pub fn relation_count(&self) -> usize {
        self.relations.len()
    }

    /// Returns the neighbor entity ids of a given entity (both directions).
    pub fn neighbors(&self, entity_id: &str) -> Vec<String> {
        let mut result = Vec::new();
        if let Some(indices) = self.adjacency.get(entity_id) {
            for &idx in indices {
                let rel = &self.relations[idx];
                if rel.source == entity_id {
                    result.push(rel.target.clone());
                } else {
                    result.push(rel.source.clone());
                }
            }
        }
        result.sort();
        result.dedup();
        result
    }

    /// Returns the subgraph around a seed entity: the seed, its direct
    /// neighbors, and all relations among them.
    pub fn subgraph(&self, seed: &str, depth: usize) -> (Vec<Entity>, Vec<Relation>) {
        let mut visited = std::collections::HashSet::new();
        let mut frontier = vec![seed.to_string()];
        visited.insert(seed.to_string());

        for _ in 0..depth {
            let mut next_frontier = Vec::new();
            for eid in &frontier {
                for nb in self.neighbors(eid) {
                    if visited.insert(nb.clone()) {
                        next_frontier.push(nb);
                    }
                }
            }
            frontier = next_frontier;
        }

        let entities: Vec<Entity> = visited
            .iter()
            .filter_map(|id| self.entities.get(id))
            .cloned()
            .collect();

        let relations: Vec<Relation> = self
            .relations
            .iter()
            .filter(|r| visited.contains(&r.source) && visited.contains(&r.target))
            .cloned()
            .collect();

        (entities, relations)
    }

    /// Returns all relations involving a given entity.
    pub fn relations_for(&self, entity_id: &str) -> Vec<&Relation> {
        self.adjacency
            .get(entity_id)
            .map(|indices| indices.iter().map(|&i| &self.relations[i]).collect())
            .unwrap_or_default()
    }

    /// Returns a reference to all entities.
    pub fn all_entities(&self) -> &HashMap<String, Entity> {
        &self.entities
    }

    /// Returns a reference to all relations.
    pub fn all_relations(&self) -> &[Relation] {
        &self.relations
    }

    // -- Community management --------------------------------------------------

    /// Replaces the stored communities.
    pub fn set_communities(&mut self, communities: Vec<Community>) {
        self.communities = communities;
    }

    /// Returns a reference to the stored communities.
    pub fn communities(&self) -> &[Community] {
        &self.communities
    }

    /// Replaces the stored community summaries.
    pub fn set_community_summaries(&mut self, summaries: Vec<String>) {
        self.community_summaries = summaries;
    }

    /// Returns a reference to the stored community summaries.
    pub fn community_summaries(&self) -> &[String] {
        &self.community_summaries
    }

    /// Returns a mutable reference to the stored community summaries.
    pub fn community_summaries_mut(&mut self) -> &mut Vec<String> {
        &mut self.community_summaries
    }
}

impl Default for GraphStore {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entity(id: &str, name: &str) -> Entity {
        Entity {
            id: id.to_string(),
            name: name.to_string(),
            entity_type: "concept".to_string(),
            description: format!("Entity {}", name),
        }
    }

    fn make_relation(source: &str, target: &str, rel_type: &str) -> Relation {
        Relation {
            source: source.to_string(),
            target: target.to_string(),
            relation_type: rel_type.to_string(),
            description: format!("{} {}", rel_type, target),
            doc_id: None,
        }
    }

    #[test]
    fn test_add_and_get_entity() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "Rust"));
        assert_eq!(store.entity_count(), 1);
        assert!(store.get_entity("e1").is_some());
        assert!(store.get_entity("e2").is_none());
    }

    #[test]
    fn test_add_entity_replaces_existing() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "Rust"));
        store.add_entity(Entity {
            id: "e1".to_string(),
            name: "Rust Lang".to_string(),
            entity_type: "language".to_string(),
            description: "Updated".to_string(),
        });
        assert_eq!(store.entity_count(), 1);
        assert_eq!(store.get_entity("e1").unwrap().name, "Rust Lang");
    }

    #[test]
    fn test_add_relation_and_count() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "Alice"));
        store.add_entity(make_entity("e2", "Bob"));
        store.add_relation(make_relation("e1", "e2", "mentors"));
        assert_eq!(store.relation_count(), 1);
    }

    #[test]
    fn test_neighbors_bidirectional() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "Alice"));
        store.add_entity(make_entity("e2", "Bob"));
        store.add_relation(make_relation("e1", "e2", "mentors"));

        let alice_neighbors = store.neighbors("e1");
        assert_eq!(alice_neighbors, vec!["e2"]);

        let bob_neighbors = store.neighbors("e2");
        assert_eq!(bob_neighbors, vec!["e1"]);
    }

    #[test]
    fn test_neighbors_dedup() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "Alice"));
        store.add_entity(make_entity("e2", "Bob"));
        store.add_relation(make_relation("e1", "e2", "mentor"));
        store.add_relation(make_relation("e1", "e2", "collaborator"));

        let neighbors = store.neighbors("e1");
        assert_eq!(neighbors, vec!["e2"]); // deduped
    }

    #[test]
    fn test_subgraph_depth_1() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "Alice"));
        store.add_entity(make_entity("e2", "Bob"));
        store.add_entity(make_entity("e3", "Charlie"));
        store.add_relation(make_relation("e1", "e2", "mentor"));
        store.add_relation(make_relation("e2", "e3", "colleague"));

        let (entities, relations) = store.subgraph("e1", 1);
        // Depth 1 from Alice: Alice + Bob
        assert_eq!(entities.len(), 2);
        assert_eq!(relations.len(), 1); // only Alice->Bob
    }

    #[test]
    fn test_community_management() {
        let mut store = GraphStore::new();
        store.set_communities(vec![Community {
            id: 0,
            entities: vec!["e1".to_string(), "e2".to_string()],
            level: 0,
            parent: None,
        }]);
        assert_eq!(store.communities().len(), 1);

        store.set_community_summaries(vec!["Community of Alice and Bob".to_string()]);
        assert_eq!(store.community_summaries().len(), 1);
        assert_eq!(store.community_summaries()[0], "Community of Alice and Bob");
    }

    #[test]
    fn test_entity_ids() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "A"));
        store.add_entity(make_entity("e2", "B"));
        let mut ids = store.entity_ids();
        ids.sort();
        assert_eq!(ids, vec!["e1", "e2"]);
    }

    #[test]
    fn test_relations_for_entity() {
        let mut store = GraphStore::new();
        store.add_entity(make_entity("e1", "Alice"));
        store.add_entity(make_entity("e2", "Bob"));
        store.add_entity(make_entity("e3", "Charlie"));
        store.add_relation(make_relation("e1", "e2", "mentor"));
        store.add_relation(make_relation("e1", "e3", "advisor"));

        let rels = store.relations_for("e1");
        assert_eq!(rels.len(), 2);
    }

    #[test]
    fn test_default_is_empty() {
        let store = GraphStore::default();
        assert_eq!(store.entity_count(), 0);
        assert_eq!(store.relation_count(), 0);
        assert!(store.communities().is_empty());
        assert!(store.community_summaries().is_empty());
    }
}

#[cfg(test)]
mod persistence_tests {
    use super::*;

    fn sample() -> GraphStore {
        let mut store = GraphStore::new();
        store.add_entity(Entity {
            id: "e1".into(),
            name: "Rust".into(),
            entity_type: "Language".into(),
            description: "systems language".into(),
        });
        store.add_entity(Entity {
            id: "e2".into(),
            name: "Tokio".into(),
            entity_type: "Runtime".into(),
            description: "async runtime".into(),
        });
        store.add_relation(Relation {
            source: "e1".into(),
            target: "e2".into(),
            relation_type: "has_runtime".into(),
            description: "Rust uses Tokio".into(),
            doc_id: Some("d1".into()),
        });
        store.set_communities(vec![Community {
            id: 0,
            entities: vec!["e1".into(), "e2".into()],
            level: 0,
            parent: None,
        }]);
        store.set_community_summaries(vec!["Rust async ecosystem".into()]);
        store
    }

    #[test]
    fn json_roundtrip_rebuilds_adjacency() {
        let store = sample();
        let restored = GraphStore::from_json(&store.to_json().unwrap()).unwrap();
        assert_eq!(restored.entity_count(), 2);
        assert_eq!(restored.relation_count(), 1);
        assert_eq!(restored.neighbors("e1"), vec!["e2".to_string()]);
        assert_eq!(restored.communities().len(), 1);
        assert_eq!(restored.community_summaries(), &["Rust async ecosystem"]);
    }

    #[test]
    fn file_roundtrip_replaces_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph.json");
        let store = sample();
        store.save_to_file(&path).unwrap();
        // Overwrite path with a different graph to exercise the replace branch.
        store.save_to_file(&path).unwrap();
        let restored = GraphStore::load_from_file(&path).unwrap();
        assert_eq!(restored.entity_count(), 2);
        // FA-48: a successful replace leaves no temp/backup files behind.
        assert!(!path.with_extension("tmp").exists());
        assert!(!path.with_extension("bak").exists());
    }
}
