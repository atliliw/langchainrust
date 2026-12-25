//! MCP Skills extension (SEP-2640, draft): a server ships human-readable
//! capability descriptions ("skills") alongside its tools, and clients discover
//! them via `skills/list` / `skills/get`.
//!
//! Design note (per the SEP): skills are exposed like an indexed directory of
//! documents — `skills/list` returns the manifest (name + description + version,
//! plus optional digest/permissions/resources metadata), `skills/get` returns
//! the full markdown body. Older servers that only return the text fields stay
//! readable: the optional metadata is defaulted, and clients can compute a
//! local content digest.
//!
//! Supported draft contract version: [`SKILLS_OVER_MCP_DRAFT_VERSION`].

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Pinned Skills-over-MCP draft contract version implemented by this crate.
pub const SKILLS_OVER_MCP_DRAFT_VERSION: &str = "sep-2640-2026-07-28-beta";

/// One auxiliary resource declared by a remote skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillResourceDescriptor {
    /// Relative resource path inside the skill bundle.
    pub path: String,
    /// Optional resource URI used with `resources/read`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// Optional SHA-256 content digest (`sha256:<hex>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Optional size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// Optional media type.
    #[serde(
        default,
        rename = "mediaType",
        alias = "media_type",
        alias = "mimeType",
        skip_serializing_if = "Option::is_none"
    )]
    pub media_type: Option<String>,
}

impl SkillResourceDescriptor {
    /// Creates a resource descriptor.
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            uri: None,
            digest: None,
            size: None,
            media_type: None,
        }
    }

    /// Sets the resource URI.
    pub fn with_uri(mut self, uri: impl Into<String>) -> Self {
        self.uri = Some(uri.into());
        self
    }

    /// Sets the content digest.
    pub fn with_digest(mut self, digest: impl Into<String>) -> Self {
        self.digest = Some(digest.into());
        self
    }

    /// Sets the size in bytes.
    pub fn with_size(mut self, size: u64) -> Self {
        self.size = Some(size);
        self
    }

    /// Sets the media type.
    pub fn with_media_type(mut self, media_type: impl Into<String>) -> Self {
        self.media_type = Some(media_type.into());
        self
    }

    fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("path".to_string(), json!(self.path));
        if let Some(uri) = &self.uri {
            map.insert("uri".to_string(), json!(uri));
        }
        if let Some(digest) = &self.digest {
            map.insert("digest".to_string(), json!(digest));
        }
        if let Some(size) = self.size {
            map.insert("size".to_string(), json!(size));
        }
        if let Some(media_type) = &self.media_type {
            map.insert("mediaType".to_string(), json!(media_type));
        }
        Value::Object(map)
    }
}

/// One skill a server can ship.
#[derive(Debug, Clone)]
pub struct McpSkill {
    /// Unique skill name (matches the `name` frontmatter in a SKILL.md).
    pub name: String,
    /// One-line description surfaced by `skills/list`.
    pub description: String,
    /// Skill version.
    pub version: String,
    /// Full markdown body, returned only by `skills/get`.
    pub content: String,
    /// Optional content digest (`sha256:<hex>`). When absent the server is
    /// legacy text-only and clients compute the digest locally.
    pub digest: Option<String>,
    /// Optional permissions declaration (`{ "network": bool, "scripts": bool }`).
    pub permissions: Option<Value>,
    /// Optional auxiliary resources exposed via resources/read.
    pub resources: Vec<SkillResourceDescriptor>,
}

/// Client-side manifest entry from `skills/list` (no body).
#[derive(Debug, Clone, Deserialize)]
pub struct SkillDescriptor {
    /// Skill name.
    pub name: String,
    /// One-line description.
    pub description: String,
    /// Skill version.
    pub version: String,
    /// Optional content digest (`sha256:<hex>`).
    #[serde(default)]
    pub digest: Option<String>,
    /// Optional permissions declaration.
    #[serde(default)]
    pub permissions: Option<Value>,
    /// Optional resource descriptors.
    #[serde(default)]
    pub resources: Vec<SkillResourceDescriptor>,
}

/// Client-side payload from `skills/get`.
#[derive(Debug, Clone, Deserialize)]
pub struct SkillBody {
    /// Skill name.
    pub name: String,
    /// Skill version.
    pub version: String,
    /// Full markdown body.
    pub content: String,
    /// Optional description (newer servers include it in `skills/get`).
    #[serde(default)]
    pub description: Option<String>,
    /// Optional content digest (`sha256:<hex>`).
    #[serde(default)]
    pub digest: Option<String>,
    /// Optional permissions declaration.
    #[serde(default)]
    pub permissions: Option<Value>,
    /// Optional resource descriptors.
    #[serde(default)]
    pub resources: Vec<SkillResourceDescriptor>,
}

impl McpSkill {
    /// Build a skill with version `"1"`.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            version: "1".to_string(),
            content: content.into(),
            digest: None,
            permissions: None,
            resources: Vec::new(),
        }
    }

    /// Override the version.
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Sets the content digest advertised in manifests.
    pub fn with_digest(mut self, digest: impl Into<String>) -> Self {
        self.digest = Some(digest.into());
        self
    }

    /// Sets the permissions declaration advertised in manifests.
    ///
    /// Expected shape: `{ "network": bool, "scripts": bool }`.
    pub fn with_permissions(mut self, permissions: Value) -> Self {
        self.permissions = Some(permissions);
        self
    }

    /// Sets the auxiliary resources advertised in manifests.
    pub fn with_resources(mut self, resources: Vec<SkillResourceDescriptor>) -> Self {
        self.resources = resources;
        self
    }

    /// Manifest entry shown by `skills/list` (no body).
    pub(crate) fn manifest(&self) -> Value {
        let mut map = Map::new();
        map.insert("name".to_string(), json!(self.name));
        map.insert("description".to_string(), json!(self.description));
        map.insert("version".to_string(), json!(self.version));
        if let Some(digest) = &self.digest {
            map.insert("digest".to_string(), json!(digest));
        }
        if let Some(permissions) = &self.permissions {
            map.insert("permissions".to_string(), permissions.clone());
        }
        if !self.resources.is_empty() {
            map.insert(
                "resources".to_string(),
                Value::Array(
                    self.resources
                        .iter()
                        .map(SkillResourceDescriptor::to_value)
                        .collect(),
                ),
            );
        }
        Value::Object(map)
    }
}

/// Ordered registry of skills exposed by a server.
#[derive(Debug, Default)]
pub(crate) struct SkillsDirectory {
    skills: Vec<McpSkill>,
}

impl SkillsDirectory {
    /// Register a skill; a later duplicate name replaces the earlier one.
    pub(crate) fn add(&mut self, skill: McpSkill) {
        self.skills.retain(|s| s.name != skill.name);
        self.skills.push(skill);
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    pub(crate) fn list(&self) -> Value {
        json!({ "skills": self.skills.iter().map(|s| s.manifest()).collect::<Vec<_>>() })
    }

    pub(crate) fn get(&self, name: &str) -> Option<Value> {
        self.skills.iter().find(|s| s.name == name).map(|s| {
            let mut map = Map::new();
            map.insert("name".to_string(), json!(s.name));
            map.insert("version".to_string(), json!(s.version));
            map.insert("content".to_string(), json!(s.content));
            map.insert("description".to_string(), json!(s.description));
            if let Some(digest) = &s.digest {
                map.insert("digest".to_string(), json!(digest));
            }
            if let Some(permissions) = &s.permissions {
                map.insert("permissions".to_string(), permissions.clone());
            }
            if !s.resources.is_empty() {
                map.insert(
                    "resources".to_string(),
                    Value::Array(
                        s.resources
                            .iter()
                            .map(SkillResourceDescriptor::to_value)
                            .collect(),
                    ),
                );
            }
            Value::Object(map)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directory_dedupes_by_name() {
        let mut dir = SkillsDirectory::default();
        dir.add(McpSkill::new("a", "desc a", "# A"));
        dir.add(McpSkill::new("a", "desc a v2", "# A v2"));
        let list = dir.list();
        let skills = list["skills"].as_array().unwrap();
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0]["version"], json!("1"));
    }

    #[test]
    fn manifest_excludes_body() {
        let skill = McpSkill::new("write", "write prose", "long body here");
        let m = skill.manifest();
        assert!(
            m.get("content").is_none(),
            "manifest must not leak the body"
        );
        assert_eq!(m["name"], json!("write"));
    }

    #[test]
    fn get_returns_body_and_unknown_is_none() {
        let mut dir = SkillsDirectory::default();
        dir.add(McpSkill::new("x", "d", "body of x"));
        let got = dir.get("x").unwrap();
        assert_eq!(got["content"], json!("body of x"));
        assert!(dir.get("missing").is_none());
    }

    #[test]
    fn manifest_and_get_carry_optional_metadata_when_present() {
        let mut dir = SkillsDirectory::default();
        dir.add(
            McpSkill::new("a", "desc", "body")
                .with_version("2")
                .with_digest("sha256:abc")
                .with_permissions(json!({"network": false, "scripts": true}))
                .with_resources(vec![SkillResourceDescriptor::new("scripts/run.sh")
                    .with_uri("skill://a/scripts/run.sh")
                    .with_digest("sha256:def")
                    .with_size(12)
                    .with_media_type("text/x-shellscript")]),
        );
        let manifest = dir.list()["skills"][0].clone();
        assert_eq!(manifest["digest"], json!("sha256:abc"));
        assert_eq!(manifest["permissions"]["scripts"], json!(true));
        assert_eq!(manifest["resources"][0]["path"], json!("scripts/run.sh"));
        assert_eq!(
            manifest["resources"][0]["mediaType"],
            json!("text/x-shellscript")
        );
        let got = dir.get("a").unwrap();
        assert_eq!(got["digest"], json!("sha256:abc"));
        assert_eq!(got["resources"][0]["digest"], json!("sha256:def"));
    }
}
