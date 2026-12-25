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

use std::collections::BTreeMap;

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

const MAX_SKILL_CONTENT_BYTES: usize = 1024 * 1024;
const MAX_SKILL_RESOURCES: usize = 128;

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    format!("sha256:{hex}")
}

fn valid_resource_path(path: &str) -> bool {
    !path.is_empty()
        && path.trim() == path
        && !path.starts_with('/')
        && !path.starts_with('\\')
        && !path.contains('\\')
        && !path.contains(':')
        && !path.chars().any(|c| c.is_control())
        && path
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

/// Skill names are identifiers and must never contain path separators,
/// drive/namespace characters, whitespace or control characters.
pub fn valid_skill_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn valid_skill_resource_uri(name: &str, path: &str, uri: &str) -> bool {
    let namespace = format!("skill://{name}/");
    uri.strip_prefix(&namespace) == Some(path)
        && !uri.chars().any(|c| c.is_whitespace() || c.is_control())
}

fn valid_digest(digest: &str) -> bool {
    digest
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit()))
}

impl McpSkill {
    /// Validates this skill before it is exposed by a server.
    pub fn validate(&self) -> Result<(), String> {
        if !valid_skill_name(&self.name) {
            return Err(format!(
                "skill name '{}' must be a safe identifier (letters, digits, '-' or '_')",
                self.name
            ));
        }
        if self.content.len() > MAX_SKILL_CONTENT_BYTES {
            return Err(format!(
                "skill content is {} bytes (limit {MAX_SKILL_CONTENT_BYTES})",
                self.content.len()
            ));
        }
        if let Some(digest) = &self.digest {
            if !valid_digest(digest) {
                return Err("skill digest must use sha256:<64 hex chars>".to_string());
            }
            let actual = sha256_hex(self.content.as_bytes());
            if digest.to_ascii_lowercase() != actual {
                return Err(format!(
                    "skill digest does not match content: declared {digest}, computed {actual}"
                ));
            }
        }
        if let Some(permissions) = &self.permissions {
            let Some(map) = permissions.as_object() else {
                return Err("skill permissions must be an object".to_string());
            };
            for (key, value) in map {
                if !matches!(key.as_str(), "network" | "scripts") {
                    return Err(format!("unknown skill permission '{key}'"));
                }
                if !value.is_boolean() {
                    return Err(format!("skill permission '{key}' must be a boolean"));
                }
            }
        }
        if self.resources.len() > MAX_SKILL_RESOURCES {
            return Err(format!(
                "skill declares {} resources (limit {MAX_SKILL_RESOURCES})",
                self.resources.len()
            ));
        }
        let mut seen_paths = std::collections::BTreeSet::new();
        for resource in &self.resources {
            if !valid_resource_path(&resource.path) {
                return Err(format!("invalid resource path '{}'", resource.path));
            }
            if !seen_paths.insert(resource.path.as_str()) {
                return Err(format!("duplicate resource path '{}'", resource.path));
            }
            if let Some(uri) = &resource.uri {
                if !valid_skill_resource_uri(&self.name, &resource.path, uri) {
                    return Err(format!(
                        "resource URI '{}' must equal 'skill://{}/{}'",
                        uri, self.name, resource.path
                    ));
                }
            }
            if let Some(digest) = &resource.digest {
                if !valid_digest(digest) {
                    return Err(format!(
                        "resource '{}' digest must use sha256:<64 hex chars>",
                        resource.path
                    ));
                }
            }
            if resource
                .size
                .is_some_and(|size| size > MAX_SKILL_CONTENT_BYTES as u64)
            {
                return Err(format!(
                    "resource '{}' exceeds {MAX_SKILL_CONTENT_BYTES} bytes",
                    resource.path
                ));
            }
        }
        Ok(())
    }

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

#[derive(Debug, Clone)]
pub(crate) struct ScopedSkill {
    /// `None` = server-wide skill visible to every caller; `Some(tenant)` =
    /// visible only to a principal with that tenant id.
    pub(crate) tenant_id: Option<String>,
    pub(crate) skill: McpSkill,
}

/// Ordered registry of skills exposed by a server.
#[derive(Debug, Default)]
pub(crate) struct SkillsDirectory {
    skills: Vec<ScopedSkill>,
}

const MAX_SKILLS_PER_DIRECTORY: usize = 256;

impl SkillsDirectory {
    /// Register a server-wide skill only when it passes [`McpSkill::validate`];
    /// invalid skills are rejected instead of being exposed to remote clients.
    /// Use [`Self::add_checked`] to observe validation errors.
    #[allow(dead_code)]
    pub(crate) fn add(&mut self, skill: McpSkill) {
        let _ = self.add_checked(skill);
    }

    /// Register a skill scoped to one tenant, returning whether it was
    /// accepted (invalid skills and capacity overflow are rejected).
    #[allow(dead_code)]
    pub(crate) fn add_for_tenant(&mut self, tenant: impl Into<String>, skill: McpSkill) -> bool {
        self.add_checked_for_tenant(tenant, skill).is_ok()
    }

    /// Validating registration returning the validation error.
    pub(crate) fn add_checked(&mut self, skill: McpSkill) -> Result<(), String> {
        skill.validate()?;
        self.add_scoped(None, skill)
    }

    /// Tenant-scoped registration returning the validation/capacity error.
    pub(crate) fn add_checked_for_tenant(
        &mut self,
        tenant: impl Into<String>,
        skill: McpSkill,
    ) -> Result<(), String> {
        skill.validate()?;
        self.add_scoped(Some(tenant.into()), skill)
    }

    fn add_scoped(&mut self, tenant_id: Option<String>, skill: McpSkill) -> Result<(), String> {
        let replaces_existing = self
            .skills
            .iter()
            .any(|s| s.tenant_id == tenant_id && s.skill.name == skill.name);
        if self.skills.len() >= MAX_SKILLS_PER_DIRECTORY && !replaces_existing {
            return Err(format!(
                "skill directory limit ({MAX_SKILLS_PER_DIRECTORY}) reached"
            ));
        }
        self.skills
            .retain(|s| !(s.tenant_id == tenant_id && s.skill.name == skill.name));
        self.skills.push(ScopedSkill { tenant_id, skill });
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    fn visible_to(scoped: &ScopedSkill, tenant: Option<&str>) -> bool {
        match &scoped.tenant_id {
            None => true,
            Some(owner_tenant) => tenant == Some(owner_tenant.as_str()),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn list(&self) -> Value {
        self.list_for(None)
    }

    /// Lists skills visible to `tenant` (server-wide + that tenant's skills).
    ///
    /// A tenant-scoped skill overrides a server-wide skill with the same name,
    /// and the manifest contains each name at most once.
    pub(crate) fn list_for(&self, tenant: Option<&str>) -> Value {
        let mut chosen: BTreeMap<&str, &ScopedSkill> = BTreeMap::new();
        for scoped in &self.skills {
            if !Self::visible_to(scoped, tenant) {
                continue;
            }
            let name = scoped.skill.name.as_str();
            match chosen.get(name) {
                None => {
                    chosen.insert(name, scoped);
                }
                Some(existing) if scoped.tenant_id.is_some() && existing.tenant_id.is_none() => {
                    chosen.insert(name, scoped);
                }
                Some(_) => {}
            }
        }
        json!({
            "skills": chosen
                .values()
                .map(|s| s.skill.manifest())
                .collect::<Vec<_>>()
        })
    }

    #[allow(dead_code)]
    pub(crate) fn get(&self, name: &str) -> Option<Value> {
        self.get_for(None, name)
    }

    /// Reads one skill visible to `tenant`, preferring a tenant-scoped skill
    /// over a server-wide skill with the same name.
    pub(crate) fn get_for(&self, tenant: Option<&str>, name: &str) -> Option<Value> {
        let scoped = tenant
            .and_then(|tenant| {
                self.skills
                    .iter()
                    .find(|s| s.tenant_id.as_deref() == Some(tenant) && s.skill.name == name)
            })
            .or_else(|| {
                self.skills
                    .iter()
                    .find(|s| s.tenant_id.is_none() && s.skill.name == name)
            })?;
        let s = &scoped.skill;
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
        Some(Value::Object(map))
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
        let content = "body";
        let digest = sha256_hex(content.as_bytes());
        let resource_digest = sha256_hex(b"script");
        let mut dir = SkillsDirectory::default();
        dir.add(
            McpSkill::new("a", "desc", content)
                .with_version("2")
                .with_digest(digest.clone())
                .with_permissions(json!({"network": false, "scripts": true}))
                .with_resources(vec![SkillResourceDescriptor::new("scripts/run.sh")
                    .with_uri("skill://a/scripts/run.sh")
                    .with_digest(resource_digest.clone())
                    .with_size(6)
                    .with_media_type("text/x-shellscript")]),
        );
        let manifest = dir.list()["skills"][0].clone();
        assert_eq!(manifest["digest"], json!(digest));
        assert_eq!(manifest["permissions"]["scripts"], json!(true));
        assert_eq!(manifest["resources"][0]["path"], json!("scripts/run.sh"));
        assert_eq!(
            manifest["resources"][0]["mediaType"],
            json!("text/x-shellscript")
        );
        let got = dir.get("a").unwrap();
        assert_eq!(got["digest"], json!(digest));
        assert_eq!(got["resources"][0]["digest"], json!(resource_digest));
    }

    #[test]
    fn invalid_digest_permissions_and_oversized_content_are_rejected() {
        let mut dir = SkillsDirectory::default();
        dir.add(McpSkill::new("bad-digest", "desc", "body").with_digest("sha256:abc"));
        dir.add(
            McpSkill::new("bad-perm", "desc", "body").with_permissions(json!({"network": "yes"})),
        );
        dir.add(
            McpSkill::new("bad-perm-key", "desc", "body").with_permissions(json!({"shell": true})),
        );
        dir.add(McpSkill::new(
            "too-big",
            "desc",
            "x".repeat(MAX_SKILL_CONTENT_BYTES + 1),
        ));
        assert!(dir.is_empty());
        assert!(dir
            .add_checked(McpSkill::new("bad", "desc", "body").with_digest("sha256:abc"))
            .is_err());
        assert!(dir.add_checked(McpSkill::new("ok", "desc", "body")).is_ok());
        assert_eq!(dir.list()["skills"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn strict_resource_path_and_uri_namespace_are_enforced() {
        for bad in [
            "../x", "/abs/x", "a\\x", "a/../x", "./a", "a//b", "a:b", " a.txt", "a.txt ", "a\u{0}b",
        ] {
            let skill = McpSkill::new("s", "d", "body")
                .with_resources(vec![SkillResourceDescriptor::new(bad)]);
            assert!(skill.validate().is_err(), "path {bad:?} should be rejected");
        }
        let wrong_uri =
            McpSkill::new("s", "d", "body")
                .with_resources(vec![
                    SkillResourceDescriptor::new("a.txt").with_uri("skill://other/a.txt")
                ]);
        assert!(wrong_uri.validate().is_err());
        let ok =
            McpSkill::new("s", "d", "body")
                .with_resources(vec![
                    SkillResourceDescriptor::new("a.txt").with_uri("skill://s/a.txt")
                ]);
        assert!(ok.validate().is_ok());
        let duplicate = McpSkill::new("s", "d", "body").with_resources(vec![
            SkillResourceDescriptor::new("a.txt"),
            SkillResourceDescriptor::new("a.txt"),
        ]);
        assert!(duplicate.validate().is_err());
    }

    #[test]
    fn unsafe_skill_names_and_traversal_uris_are_rejected() {
        for bad in ["../x", "a/b", "a\\b", "a:b", "a b", "", "a\nb"] {
            let skill = McpSkill::new(bad, "d", "body");
            assert!(
                skill.validate().is_err(),
                "skill name {bad:?} should be rejected"
            );
        }
        for bad_uri in [
            "skill://s/../other/a.txt",
            "skill://s/a.txt/../x",
            "skill://s/./a.txt",
            "skill://s/other.txt",
            "skill://s/a.txt ",
        ] {
            let skill = McpSkill::new("s", "d", "body")
                .with_resources(vec![SkillResourceDescriptor::new("a.txt").with_uri(bad_uri)]);
            assert!(
                skill.validate().is_err(),
                "URI {bad_uri:?} should be rejected"
            );
        }
        let mut dir = SkillsDirectory::default();
        assert!(!dir.add_for_tenant("t1", McpSkill::new("bad/name", "d", "body")));
        assert!(dir.add_for_tenant("t1", McpSkill::new("ok", "d", "body")));
    }

    #[test]
    fn tenant_skill_overrides_server_wide_without_duplicate_listing() {
        let mut dir = SkillsDirectory::default();
        dir.add(McpSkill::new("reader", "global", "body v1").with_version("1"));
        assert!(dir.add_for_tenant(
            "t1",
            McpSkill::new("reader", "tenant", "body v2").with_version("2"),
        ));
        let t1 = dir.list_for(Some("t1"));
        let skills = t1["skills"].as_array().unwrap();
        assert_eq!(
            skills.len(),
            1,
            "tenant list must contain one entry per name"
        );
        assert_eq!(skills[0]["version"], json!("2"));
        assert_eq!(
            dir.get_for(Some("t1"), "reader").unwrap()["content"],
            json!("body v2")
        );
        // Other tenants and anonymous callers still see the server-wide skill.
        assert_eq!(
            dir.get_for(Some("t2"), "reader").unwrap()["content"],
            json!("body v1")
        );
        assert_eq!(
            dir.get_for(None, "reader").unwrap()["content"],
            json!("body v1")
        );
        let t2 = dir.list_for(Some("t2"));
        assert_eq!(t2["skills"].as_array().unwrap().len(), 1);
        assert_eq!(t2["skills"][0]["version"], json!("1"));
    }
}
