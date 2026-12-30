// lc-tools/src/skills.rs
//! Agent Skills (SKILL.md) loader with progressive disclosure (D1, v0.22.1).
//!
//! Parses the ecosystem-standard Agent Skills skill bundle — a directory whose entry point is a
//! `SKILL.md` file with YAML frontmatter. Exposes two views:
//! - [`Skill::disclosure_view`]: name + one-line description only, safe to show to the model up
//!   front (low token cost, no body leakage).
//! - [`Skill::full_text`]: the complete skill body, loaded only once the model actually selects
//!   the skill (progressive disclosure).
//!
//! Execution sandboxing is intentionally NOT implemented: a skill's auxiliary scripts/templates
//! are surfaced as metadata, leaving execution to the caller (and out of scope here).

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Error while loading or parsing a skill bundle.
#[derive(Debug, thiserror::Error)]
pub enum SkillError {
    /// The directory does not contain a `SKILL.md` entry point.
    #[error("skill directory missing SKILL.md: {0}")]
    MissingSkillFile(String),
    /// The frontmatter is malformed.
    #[error("invalid SKILL.md frontmatter: {0}")]
    Frontmatter(String),
    /// Required frontmatter fields are absent.
    #[error("SKILL.md missing required field: {0}")]
    MissingField(String),
    /// I/O failure reading the skill directory.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A declared permission or isolation requirement is not satisfied.
    #[error("skill execution not authorized: {0}")]
    PermissionDenied(String),
    /// A resource path escaped the skill directory or exceeded limits.
    #[error("skill resource rejected: {0}")]
    ResourcePath(String),
}

/// Maximum size of a `SKILL.md` file in bytes.
pub const MAX_SKILL_MD_BYTES: u64 = 1024 * 1024;
/// Maximum size of a single auxiliary resource in bytes.
pub const MAX_RESOURCE_BYTES: u64 = 1024 * 1024;
/// Maximum number of files in one skill bundle manifest.
pub const MAX_BUNDLE_ENTRIES: usize = 512;

/// One file in a skill bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillBundleEntry {
    /// Relative path inside the bundle (forward-slash separated).
    pub path: String,
    /// SHA-256 digest of the file content (`sha256:<hex>`).
    pub digest: String,
    /// File size in bytes.
    pub size: u64,
}

/// Capabilities declared by a skill bundle.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillPermissions {
    /// The skill may access the network when executed.
    pub network: bool,
    /// The skill may run auxiliary scripts when executed.
    pub scripts: bool,
}

/// Explicit authorization to execute a skill's active parts.
///
/// The digest must match the current `SKILL.md`; any content change requires a
/// new authorization decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillExecutionApproval {
    /// Approved `SKILL.md` content digest.
    pub digest: String,
    /// Whether the host allows scripts for this skill.
    pub scripts_allowed: bool,
    /// Whether the host allows network access.
    pub network_allowed: bool,
    /// Approved bundle manifest digest, when the host approved the whole
    /// bundle. When `None`, changes to files other than `SKILL.md` after load
    /// are still rejected by comparing against the loaded bundle digest.
    #[serde(default)]
    pub bundle_digest: Option<String>,
    /// Whether the execution environment is isolated (not a bare process).
    pub sandboxed: bool,
}

/// Required head matter of a SKILL.md file.
///
/// `name` and `description` are surfaced as `Option` so that a missing required field is
/// reported via [`SkillError::MissingField`] (with a field-specific message) rather than a
/// generic YAML deserialization error.
#[derive(Debug, Clone, Deserialize)]
pub struct SkillFrontmatter {
    /// Skill name (unique identifier).
    pub name: Option<String>,
    /// One-line description shown for progressive disclosure.
    pub description: Option<String>,
    /// Optional files/scripts that belong to the skill bundle.
    #[serde(default)]
    #[allow(dead_code)]
    pub allowed_tools: Option<Vec<String>>,
    /// Optional extra vendor-defined fields are preserved as opaque metadata.
    #[serde(flatten)]
    #[allow(dead_code)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[cfg(feature = "remote-skills")]
pub(crate) fn preview_skill(dir: &Path) -> Result<(String, String, String), SkillError> {
    let path = dir.join("SKILL.md");
    if !fs::symlink_metadata(&path)?.file_type().is_file() {
        return Err(SkillError::ResourcePath(
            "SKILL.md must be a regular file".into(),
        ));
    }
    let bytes = read_limited(&path, MAX_SKILL_MD_BYTES, "SKILL.md")?;
    let text =
        std::str::from_utf8(&bytes).map_err(|error| SkillError::Frontmatter(error.to_string()))?;
    let (frontmatter, _) = parse_frontmatter(text, &path)?;
    Ok((
        frontmatter.name.unwrap_or_default(),
        frontmatter.description.unwrap_or_default(),
        sha256_hex(&bytes),
    ))
}

/// A parsed, loadable skill unit.
#[derive(Debug, Clone)]
pub struct Skill {
    frontmatter: SkillFrontmatter,
    /// Full markdown body (frontmatter stripped).
    body: String,
    /// Directory containing the bundle (for resolving auxiliary files).
    dir: PathBuf,
    /// Stable digest of the loaded SKILL.md bytes.
    digest: String,
    /// Digest over the sorted bundle manifest.
    bundle_digest: String,
    /// Files present in the bundle when it was loaded.
    bundle: Vec<SkillBundleEntry>,
}

impl Skill {
    /// Load a skill bundle from a directory containing `SKILL.md`.
    pub fn load(dir: impl Into<PathBuf>) -> Result<Self, SkillError> {
        let dir = dir.into();
        let skill_path = dir.join("SKILL.md");
        match fs::symlink_metadata(&skill_path) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(SkillError::ResourcePath(
                    "SKILL.md must not be a symlink".to_string(),
                ));
            }
            Ok(metadata) if !metadata.is_file() => {
                return Err(SkillError::MissingSkillFile(
                    skill_path.display().to_string(),
                ));
            }
            Ok(_) => {}
            Err(_) => {
                return Err(SkillError::MissingSkillFile(
                    skill_path.display().to_string(),
                ));
            }
        }
        let bytes = read_limited(&skill_path, MAX_SKILL_MD_BYTES, "SKILL.md")?;
        let raw = String::from_utf8(bytes).map_err(|error| {
            SkillError::Frontmatter(format!("{}: {error}", skill_path.display()))
        })?;
        let (frontmatter, body) = parse_frontmatter(&raw, &skill_path)?;
        let _ = permissions_from_frontmatter(&frontmatter)?;
        let digest = sha256_hex(raw.as_bytes());
        let bundle = bundle_manifest(&dir)?;
        let bundle_digest = bundle_manifest_digest(&bundle);
        Ok(Self {
            frontmatter,
            body,
            dir,
            digest,
            bundle_digest,
            bundle,
        })
    }

    /// Scan a root directory for all skill bundle directories (each containing `SKILL.md`).
    pub fn scan(root: impl AsRef<Path>) -> Result<Vec<Self>, SkillError> {
        let mut skills = Vec::new();
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            // Never follow directory symlinks out of the scan root.
            if file_type.is_symlink() || !file_type.is_dir() {
                continue;
            }
            let path = entry.path();
            if path.join("SKILL.md").is_file() {
                skills.push(Self::load(&path)?);
            }
        }
        Ok(skills)
    }

    /// Skill name (unique identifier).
    ///
    /// Safe because [`Skill::load`] rejects a missing/empty `name`; [`Skill`] can therefore
    /// never be constructed with `None` here.
    pub fn name(&self) -> &str {
        self.frontmatter.name.as_deref().unwrap_or_default()
    }

    /// One-line description, safe for up-front listing.
    ///
    /// Safe for the same invariant as [`Skill::name`].
    pub fn description(&self) -> &str {
        self.frontmatter.description.as_deref().unwrap_or_default()
    }

    /// Progressive disclosure: name + description only. Low token cost, no body leakage.
    ///
    /// This is what the agent should see in its system prompt *before* selecting a skill.
    pub fn disclosure_view(&self) -> String {
        format!("{}: {}", self.name(), self.description())
    }

    /// Full skill body, loaded only after the model selects this skill.
    pub fn full_text(&self) -> String {
        format!(
            "# Skill: {}\n\n## Description\n{}\n\n## Instructions\n\n{}",
            self.name(),
            self.description(),
            self.body
        )
    }

    /// The bundle directory (for resolving auxiliary files/scripts).
    pub fn directory(&self) -> &Path {
        &self.dir
    }

    /// Stable digest of the loaded SKILL.md content.
    pub fn content_digest(&self) -> &str {
        &self.digest
    }

    /// Digest over the sorted bundle manifest (SKILL.md + auxiliary files).
    pub fn bundle_digest(&self) -> &str {
        &self.bundle_digest
    }

    /// Files present in the bundle when it was loaded.
    pub fn bundle_manifest(&self) -> &[SkillBundleEntry] {
        &self.bundle
    }

    /// Capabilities declared in the frontmatter `permissions` object.
    ///
    /// Unknown permission keys or non-boolean values are rejected at load time.
    pub fn permissions(&self) -> SkillPermissions {
        permissions_from_frontmatter(&self.frontmatter).unwrap_or_default()
    }

    /// Checks whether the active parts of this skill may execute.
    ///
    /// Re-reads the current `SKILL.md` and bundle manifest from disk so content
    /// or script/resource changes after approval/load are rejected.
    pub fn authorize_execution(&self, approval: &SkillExecutionApproval) -> Result<(), SkillError> {
        let skill_path = self.dir.join("SKILL.md");
        let bytes = read_limited(&skill_path, MAX_SKILL_MD_BYTES, "SKILL.md")?;
        let current_digest = sha256_hex(&bytes);
        if approval.digest != self.digest || approval.digest != current_digest {
            return Err(SkillError::PermissionDenied(
                "skill content changed after approval; re-evaluate authorization".to_string(),
            ));
        }
        let manifest = bundle_manifest(&self.dir)?;
        let current_bundle_digest = bundle_manifest_digest(&manifest);
        if current_bundle_digest != self.bundle_digest {
            return Err(SkillError::PermissionDenied(
                "skill bundle changed after load; re-evaluate authorization".to_string(),
            ));
        }
        match &approval.bundle_digest {
            Some(expected) if *expected != current_bundle_digest => {
                return Err(SkillError::PermissionDenied(
                    "skill bundle changed after approval; re-evaluate authorization".to_string(),
                ));
            }
            _ => {}
        }
        // Re-parse the currently approved content so permission changes cannot
        // be smuggled in with an unchanged cached struct.
        let raw = String::from_utf8(bytes).map_err(|error| {
            SkillError::Frontmatter(format!("{}: {error}", skill_path.display()))
        })?;
        let (frontmatter, _) = parse_frontmatter(&raw, &skill_path)?;
        let permissions = permissions_from_frontmatter(&frontmatter)?;
        if permissions.scripts && (!approval.scripts_allowed || !approval.sandboxed) {
            return Err(SkillError::PermissionDenied(
                "skill scripts require explicit approval and an isolated execution environment"
                    .to_string(),
            ));
        }
        if permissions.network && !approval.network_allowed {
            return Err(SkillError::PermissionDenied(
                "skill requires network access that is not authorized".to_string(),
            ));
        }
        Ok(())
    }

    /// Reads one auxiliary resource confined to the skill directory.
    ///
    /// Rejects `..`, absolute paths, symlinks, files over 1 MiB and any content
    /// that no longer matches the bundle manifest recorded at load time.
    ///
    /// Path checks provide only best-effort protection against same-user
    /// symlink races. After reading the file, this method verifies its digest
    /// against the bundle manifest before returning the bytes.
    pub fn read_resource(&self, relative: &str) -> Result<Vec<u8>, SkillError> {
        let normalized = safe_relative_path(relative)?;
        let root = self.dir.canonicalize()?;
        let target = self.dir.join(&normalized);
        reject_symlink_components(&self.dir, &normalized)?;
        let canonical = target
            .canonicalize()
            .map_err(|error| SkillError::ResourcePath(format!("resource '{relative}': {error}")))?;
        if !canonical.starts_with(&root) || canonical == root {
            return Err(SkillError::ResourcePath(format!(
                "resource '{relative}' resolves outside the skill directory"
            )));
        }
        let bytes = read_limited(&canonical, MAX_RESOURCE_BYTES, relative)?;
        let digest = sha256_hex(&bytes);
        let entry = self
            .bundle
            .iter()
            .find(|entry| entry.path == normalized)
            .ok_or_else(|| {
                SkillError::ResourcePath(format!(
                    "resource '{relative}' is not part of the loaded skill bundle"
                ))
            })?;
        if entry.digest != digest {
            return Err(SkillError::ResourcePath(format!(
                "resource '{relative}' changed after the bundle was loaded"
            )));
        }
        Ok(bytes)
    }
}

fn read_limited(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>, SkillError> {
    use std::io::Read as _;
    // Open once and inspect the opened handle's metadata to narrow the
    // path-check/open race; callers additionally verify the bundle digest.
    //
    // Residual boundary: std cannot open with O_NOFOLLOW portably without an
    // OS-specific flag, so a same-user attacker swapping a path component in
    // the canonicalize->open window can still race this read. The bundle digest
    // check after the read and `authorize_execution` re-reading the current
    // bundle remain the authoritative content-integrity gate.
    let mut file = fs::File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(SkillError::ResourcePath(format!(
            "{label} is not a regular file"
        )));
    }
    if metadata.len() > max_bytes {
        return Err(SkillError::ResourcePath(format!(
            "{label} is larger than {max_bytes} bytes"
        )));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(SkillError::ResourcePath(format!(
            "{label} is larger than {max_bytes} bytes"
        )));
    }
    Ok(bytes)
}

fn safe_relative_path(relative: &str) -> Result<String, SkillError> {
    let relative_path = Path::new(relative);
    if relative.trim().is_empty()
        || relative_path.is_absolute()
        || relative.contains(':')
        || relative.chars().any(char::is_control)
        || relative
            .split(['/', '\\'])
            .any(|component| component.is_empty() || component == ".." || component == ".")
    {
        return Err(SkillError::ResourcePath(format!(
            "resource '{relative}' is not a safe relative path"
        )));
    }
    Ok(relative.replace('\\', "/"))
}

fn reject_symlink_components(root: &Path, relative: &str) -> Result<(), SkillError> {
    let mut current = root.to_path_buf();
    for component in relative.split('/') {
        current.push(component);
        let metadata = fs::symlink_metadata(&current)
            .map_err(|error| SkillError::ResourcePath(format!("resource '{relative}': {error}")))?;
        if metadata.file_type().is_symlink() {
            return Err(SkillError::ResourcePath(format!(
                "resource '{relative}' contains a symlink"
            )));
        }
    }
    Ok(())
}

fn permissions_from_frontmatter(
    frontmatter: &SkillFrontmatter,
) -> Result<SkillPermissions, SkillError> {
    let Some(value) = frontmatter.extra.get("permissions") else {
        return Ok(SkillPermissions::default());
    };
    let Some(map) = value.as_object() else {
        return Err(SkillError::Frontmatter(
            "permissions must be a mapping of booleans".to_string(),
        ));
    };
    let mut permissions = SkillPermissions::default();
    for (key, value) in map {
        let Some(enabled) = value.as_bool() else {
            return Err(SkillError::Frontmatter(format!(
                "permission '{key}' must be a boolean"
            )));
        };
        match key.as_str() {
            "network" => permissions.network = enabled,
            "scripts" => permissions.scripts = enabled,
            other => {
                return Err(SkillError::Frontmatter(format!(
                    "unknown skill permission '{other}'"
                )))
            }
        }
    }
    Ok(permissions)
}

fn bundle_manifest(root: &Path) -> Result<Vec<SkillBundleEntry>, SkillError> {
    fn visit(
        root: &Path,
        dir: &Path,
        entries: &mut Vec<SkillBundleEntry>,
    ) -> Result<(), SkillError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            let path = entry.path();
            if file_type.is_symlink() {
                return Err(SkillError::ResourcePath(format!(
                    "skill bundle contains a symlink: {}",
                    path.strip_prefix(root).unwrap_or(&path).display()
                )));
            }
            if file_type.is_dir() {
                visit(root, &path, entries)?;
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            if entries.len() >= MAX_BUNDLE_ENTRIES {
                return Err(SkillError::ResourcePath(format!(
                    "skill bundle exceeds {MAX_BUNDLE_ENTRIES} files"
                )));
            }
            let bytes = read_limited(&path, MAX_RESOURCE_BYTES, "skill bundle file")?;
            let relative = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            entries.push(SkillBundleEntry {
                path: relative,
                digest: sha256_hex(&bytes),
                size: bytes.len() as u64,
            });
        }
        Ok(())
    }
    let mut entries = Vec::new();
    visit(root, root, &mut entries)?;
    entries.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(entries)
}

fn bundle_manifest_digest(entries: &[SkillBundleEntry]) -> String {
    let mut input = String::new();
    for entry in entries {
        input.push_str(&entry.path);
        input.push('\0');
        input.push_str(&entry.digest);
        input.push('\0');
        input.push_str(&entry.size.to_string());
        input.push('\n');
    }
    sha256_hex(input.as_bytes())
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    format!("sha256:{hex}")
}

/// Splits a SKILL.md file into (frontmatter, body). Frontmatter is delimited by `---` lines.
fn parse_frontmatter(raw: &str, path: &Path) -> Result<(SkillFrontmatter, String), SkillError> {
    let stripped = raw.strip_prefix('\u{feff}').unwrap_or(raw); // tolerate a leading BOM
    let first_newline = stripped.find('\n').ok_or_else(|| {
        SkillError::Frontmatter(format!("{}: no newline after opening ---", path.display()))
    })?;
    let opening = stripped[..first_newline].trim_end_matches('\r');
    if opening.trim() != "---" {
        return Err(SkillError::MissingField(
            "frontmatter block (---...) missing".into(),
        ));
    }
    let rest = &stripped[first_newline + 1..];

    // The closing delimiter must be a line containing only `---`, not a
    // prefix such as `---metadata`.
    let mut offset = 0usize;
    let mut delimiters = None;
    for line in rest.split_inclusive('\n') {
        let content = line.trim_end_matches(['\r', '\n']);
        if content.trim() == "---" {
            delimiters = Some((offset, offset + line.len()));
            break;
        }
        offset += line.len();
    }
    let Some((yaml_end, body_start)) = delimiters else {
        return Err(SkillError::Frontmatter(format!(
            "{}: no closing --- for frontmatter",
            path.display()
        )));
    };
    let yaml = &rest[..yaml_end];
    let body = &rest[body_start..];

    let frontmatter: SkillFrontmatter = serde_yaml::from_str(yaml)
        .map_err(|e| SkillError::Frontmatter(format!("{}: {}", path.display(), e)))?;
    match &frontmatter.name {
        Some(n) if !n.trim().is_empty() => {}
        _ => return Err(SkillError::MissingField("name".into())),
    }
    match &frontmatter.description {
        Some(d) if !d.trim().is_empty() => {}
        _ => return Err(SkillError::MissingField("description".into())),
    }
    Ok((frontmatter, body.trim_matches('\n').to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_skill(dir: &Path, name: &str, description: &str, body: &str) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let frontmatter = format!("---\nname: {name}\ndescription: {description}\n---\n\n");
        let p = dir.join("SKILL.md");
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(format!("{frontmatter}{body}").as_bytes())
            .unwrap();
        p
    }

    #[test]
    fn parses_frontmatter_and_body() {
        let dir = tempfile::tempdir().unwrap();
        write_skill(
            dir.path(),
            "web_search",
            "Searches the web",
            "Do a search then summarize.",
        );
        let skill = Skill::load(dir.path()).unwrap();
        assert_eq!(skill.name(), "web_search");
        assert_eq!(skill.description(), "Searches the web");
        assert!(skill.full_text().contains("Do a search then summarize."));
    }

    #[test]
    fn disclosure_view_excludes_body() {
        let dir = tempfile::tempdir().unwrap();
        write_skill(dir.path(), "secret", "Just a name", "<!-- SECRET BODY -->");
        let skill = Skill::load(dir.path()).unwrap();
        assert_eq!(skill.disclosure_view(), "secret: Just a name");
        assert!(!skill.disclosure_view().contains("SECRET BODY"));
        assert!(skill.full_text().contains("SECRET BODY"));
    }

    #[test]
    fn missing_skill_file_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = Skill::load(dir.path()).unwrap_err();
        assert!(matches!(err, SkillError::MissingSkillFile(_)));
    }

    #[test]
    fn frontmatter_requires_exact_delimiter_lines() {
        let dir = tempfile::tempdir().unwrap();
        write_skill(dir.path(), "valid", "Valid skill", "body");
        let path = dir.path().join("SKILL.md");
        let valid = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, valid.replace("---\n\nbody", "---metadata\n\nbody")).unwrap();
        assert!(matches!(
            Skill::load(dir.path()),
            Err(SkillError::Frontmatter(_))
        ));
    }

    #[test]
    fn missing_required_field_errors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("SKILL.md");
        std::fs::write(&p, "---\ndescription: no name here\n---\n\nbody").unwrap();
        let err = Skill::load(dir.path()).unwrap_err();
        assert!(matches!(err, SkillError::MissingField(_)));
    }

    #[test]
    fn skill_digest_permissions_and_authorization_are_enforced() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("SKILL.md"),
            "---\nname: risky\ndescription: runs scripts\npermissions:\n  scripts: true\n  network: true\n---\n\nbody",
        )
        .unwrap();
        let skill = Skill::load(dir.path()).unwrap();
        let permissions = skill.permissions();
        assert!(permissions.scripts && permissions.network);
        let approval = SkillExecutionApproval {
            digest: skill.content_digest().to_string(),
            scripts_allowed: true,
            network_allowed: true,
            bundle_digest: Some(skill.bundle_digest().to_string()),
            sandboxed: true,
        };
        assert!(skill.authorize_execution(&approval).is_ok());

        let no_sandbox = SkillExecutionApproval {
            sandboxed: false,
            ..approval.clone()
        };
        assert!(matches!(
            skill.authorize_execution(&no_sandbox),
            Err(SkillError::PermissionDenied(_))
        ));
        let no_network = SkillExecutionApproval {
            network_allowed: false,
            ..approval.clone()
        };
        assert!(matches!(
            skill.authorize_execution(&no_network),
            Err(SkillError::PermissionDenied(_))
        ));
        let stale = SkillExecutionApproval {
            digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000"
                .to_string(),
            ..approval
        };
        assert!(matches!(
            skill.authorize_execution(&stale),
            Err(SkillError::PermissionDenied(_))
        ));

        // Pure text skills remain usable without script/network approval.
        let text_dir = tempfile::tempdir().unwrap();
        write_skill(text_dir.path(), "doc", "plain text", "instructions only");
        let text = Skill::load(text_dir.path()).unwrap();
        assert!(!text.permissions().scripts && !text.permissions().network);
    }

    #[test]
    fn skill_resources_are_confined_to_the_bundle() {
        let dir = tempfile::tempdir().unwrap();
        write_skill(dir.path(), "res", "resources", "body");
        std::fs::create_dir_all(dir.path().join("assets")).unwrap();
        std::fs::write(dir.path().join("assets/data.txt"), "ok").unwrap();
        let skill = Skill::load(dir.path()).unwrap();
        assert_eq!(skill.read_resource("assets/data.txt").unwrap(), b"ok");
        assert!(matches!(
            skill.read_resource("../escape.txt"),
            Err(SkillError::ResourcePath(_))
        ));
        assert!(matches!(
            skill.read_resource("assets/../../escape.txt"),
            Err(SkillError::ResourcePath(_))
        ));
    }

    #[test]
    fn safe_relative_paths_reject_cross_platform_traversal_and_drive_paths() {
        for bad in [
            "../escape.txt",
            "..\\escape.txt",
            "assets/../../escape.txt",
            "assets\\..\\escape.txt",
            "/etc/passwd",
            "\\etc\\passwd",
            "C:\\Windows\\system32\\x.dll",
            "C:foo.txt",
            "\\\\server\\share\\secret.txt",
            "assets//data.txt",
            "assets\\\\data.txt",
            "./a.txt",
            "assets/./a.txt",
            "assets/a\0.txt",
            "   ",
            "",
        ] {
            assert!(
                safe_relative_path(bad).is_err(),
                "resource path {bad:?} must be rejected"
            );
        }
        assert_eq!(
            safe_relative_path("assets/data.txt").unwrap(),
            "assets/data.txt"
        );
        assert_eq!(
            safe_relative_path("assets\\data.txt").unwrap(),
            "assets/data.txt"
        );
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn skill_resources_reject_symlink_escape() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        write_skill(dir.path(), "res", "resources", "body");
        // Keep the digest identical so the path check must reject the swap.
        let resource = dir.path().join("link.txt");
        let external = outside.path().join("secret.txt");
        std::fs::write(&resource, "same bytes").unwrap();
        std::fs::write(&external, "same bytes").unwrap();
        let skill = Skill::load(dir.path()).unwrap();
        assert_eq!(skill.read_resource("link.txt").unwrap(), b"same bytes");
        std::fs::remove_file(&resource).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&external, &resource).unwrap();
        #[cfg(windows)]
        if let Err(error) = std::os::windows::fs::symlink_file(&external, &resource) {
            // Windows without Developer Mode may require SeCreateSymbolicLinkPrivilege.
            if error.raw_os_error() == Some(1314) {
                eprintln!("Cannot create a symlink without the Windows privilege");
                return;
            }
            panic!("failed to create test symlink: {error}");
        }
        assert!(matches!(
            skill.read_resource("link.txt"),
            Err(SkillError::ResourcePath(_))
        ));
    }

    #[test]
    fn skill_authorization_rejects_content_and_bundle_changes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("SKILL.md"),
            "---\nname: risky\ndescription: runs scripts\npermissions:\n  scripts: true\n---\n\nbody",
        )
        .unwrap();
        std::fs::create_dir_all(dir.path().join("scripts")).unwrap();
        std::fs::write(dir.path().join("scripts/run.sh"), "echo v1").unwrap();
        let skill = Skill::load(dir.path()).unwrap();
        assert!(skill
            .bundle_manifest()
            .iter()
            .any(|e| e.path == "scripts/run.sh"));
        let approval = SkillExecutionApproval {
            digest: skill.content_digest().to_string(),
            scripts_allowed: true,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest().to_string()),
            sandboxed: true,
        };
        assert!(skill.authorize_execution(&approval).is_ok());
        assert_eq!(skill.read_resource("scripts/run.sh").unwrap(), b"echo v1");

        // Changing SKILL.md after approval/load invalidates authorization.
        std::fs::write(
            dir.path().join("SKILL.md"),
            "---\nname: risky\ndescription: runs scripts\npermissions:\n  scripts: true\n---\n\nchanged",
        )
        .unwrap();
        assert!(matches!(
            skill.authorize_execution(&approval),
            Err(SkillError::PermissionDenied(_))
        ));

        // Restore SKILL.md, then change a script: bundle digest and resource
        // digest checks both reject the stale approval/content.
        std::fs::write(
            dir.path().join("SKILL.md"),
            "---\nname: risky\ndescription: runs scripts\npermissions:\n  scripts: true\n---\n\nbody",
        )
        .unwrap();
        std::fs::write(dir.path().join("scripts/run.sh"), "echo v2").unwrap();
        assert!(matches!(
            skill.authorize_execution(&approval),
            Err(SkillError::PermissionDenied(_))
        ));
        assert!(matches!(
            skill.read_resource("scripts/run.sh"),
            Err(SkillError::ResourcePath(_))
        ));
        // A newly added resource is not in the loaded manifest.
        std::fs::write(dir.path().join("scripts/new.sh"), "echo new").unwrap();
        assert!(matches!(
            skill.read_resource("scripts/new.sh"),
            Err(SkillError::ResourcePath(_))
        ));
    }

    #[test]
    fn unknown_or_invalid_permissions_are_rejected_at_load() {
        let unknown = tempfile::tempdir().unwrap();
        std::fs::write(
            unknown.path().join("SKILL.md"),
            "---\nname: x\ndescription: y\npermissions:\n  scripts: true\n  shell: true\n---\n\nbody",
        )
        .unwrap();
        assert!(matches!(
            Skill::load(unknown.path()),
            Err(SkillError::Frontmatter(_))
        ));

        let non_bool = tempfile::tempdir().unwrap();
        std::fs::write(
            non_bool.path().join("SKILL.md"),
            "---\nname: x\ndescription: y\npermissions:\n  network: yes-please\n---\n\nbody",
        )
        .unwrap();
        assert!(matches!(
            Skill::load(non_bool.path()),
            Err(SkillError::Frontmatter(_))
        ));
    }

    #[test]
    fn oversized_skill_md_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let mut content = String::from("---\nname: big\ndescription: big\n---\n\n");
        content.push_str(&"a".repeat(MAX_SKILL_MD_BYTES as usize));
        std::fs::write(dir.path().join("SKILL.md"), content).unwrap();
        assert!(matches!(
            Skill::load(dir.path()),
            Err(SkillError::ResourcePath(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn scan_ignores_symlinked_directories() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        write_skill(&root.path().join("a"), "a", "skill A", "body a");
        write_skill(&outside.path().join("escaped"), "escaped", "outside", "bad");
        std::os::unix::fs::symlink(outside.path(), root.path().join("link")).unwrap();
        let skills = Skill::scan(root.path()).unwrap();
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].name(), "a");
    }

    #[cfg(unix)]
    #[test]
    fn bundles_with_symlinks_are_rejected_on_load() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), "nope").unwrap();
        write_skill(dir.path(), "res", "resources", "body");
        std::os::unix::fs::symlink(
            outside.path().join("secret.txt"),
            dir.path().join("link.txt"),
        )
        .unwrap();
        assert!(matches!(
            Skill::load(dir.path()),
            Err(SkillError::ResourcePath(_))
        ));
    }

    #[test]
    fn scan_finds_only_skill_dirs() {
        let root = tempfile::tempdir().unwrap();
        write_skill(&root.path().join("a"), "a", "skill A", "body a");
        write_skill(&root.path().join("b"), "b", "skill B", "body b");
        std::fs::create_dir(root.path().join("plain")).unwrap();
        let skills = Skill::scan(root.path()).unwrap();
        assert_eq!(skills.len(), 2);
    }

    #[test]
    fn stale_loaded_skill_cannot_authorize_a_newer_disk_content() {
        let dir = tempfile::tempdir().unwrap();
        write_skill(dir.path(), "stale", "stale skill", "body v1");
        let loaded = Skill::load(dir.path()).unwrap();
        // Disk content changes after load; approval is minted for the new content.
        write_skill(dir.path(), "stale", "stale skill", "body v2");
        let current = Skill::load(dir.path()).unwrap();
        let approval = SkillExecutionApproval {
            digest: current.content_digest().to_string(),
            scripts_allowed: false,
            network_allowed: false,
            bundle_digest: Some(current.bundle_digest().to_string()),
            sandboxed: true,
        };
        assert!(matches!(
            loaded.authorize_execution(&approval),
            Err(SkillError::PermissionDenied(_))
        ));
        assert!(current.authorize_execution(&approval).is_ok());
    }
}
