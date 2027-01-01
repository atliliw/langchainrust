//! Remote Skills over MCP. The original body-by-name mode remains the default.
//! After discovery, opt into the URI/manifest contract using
//! [`RemoteSkillClient::with_resource_contract`]. Only fixed, text-only
//! `skill://<name>/SKILL.md` bundles are accepted in that mode. The
//! authenticated transport and client must be replaced on identity changes.
//!
//! Pinned draft contract: [`SKILLS_OVER_MCP_DRAFT_VERSION`] (SEP-2640 /
//! `skills-over-mcp` beta). The client reads:
//!
//! - `skills/list`: manifest entries (`name`, `description`, `version`, and
//!   optional `digest`, `permissions`, `resources`);
//! - `skills/get`: full markdown body plus metadata;
//! - `resources/read`: text content of a listed skill resource.
//!
//! Legacy text-only servers remain readable: a missing `digest` is computed
//! locally from the body, missing permissions default to no network/scripts,
//! and missing resources mean none. Those skills are marked `legacy = true`.
//! Binary (`blob`) resources are not supported and return an explicit error.
//!
//! Script execution requires an explicit [`SkillExecutionApproval`] matching
//! the current remote content digest and bundle digest, and an
//! [`ExecutionEnvironment`] that declares file isolation, resource limits and
//! (when the skill requests network) network control. A plain local subprocess
//! is rejected. Credentials are never part of the skill body, approval or
//! execution command.
//!
//! # Feature
//!
//! This module requires the `remote-skills` feature (or the `lc` facade's
//! `mcp` feature). Run its tests with:
//!
//! ```text
//! cargo test -p lc-tools --features remote-skills --lib skills
//! ```
//!
//! The [`StatelessMcpSkillTransport`] adapter additionally needs the optional
//! `lc-mcp` dependency, which is only enabled by this feature.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use fs4::{FileExt, TryLockError};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::execution_env::{
    CommandOutput, EnvironmentCapabilities, EnvironmentCommand, EnvironmentHandle,
    ExecutionEnvironment,
};
use crate::skills::{sha256_hex, SkillExecutionApproval, SkillPermissions};

/// Pinned Skills-over-MCP draft contract version implemented here.
///
/// Upstream draft: <https://skills.extensions.modelcontextprotocol.io/specification/beta/skills>
pub const SKILLS_OVER_MCP_DRAFT_VERSION: &str = "sep-2640-2026-07-28-beta";
/// Maximum markdown body size accepted from a remote skill.
pub const MAX_REMOTE_SKILL_BODY_BYTES: usize = 1024 * 1024;
/// Maximum size of one remote skill resource.
pub const MAX_REMOTE_SKILL_RESOURCE_BYTES: usize = 1024 * 1024;
/// Maximum number of resources declared by one remote skill.
pub const MAX_REMOTE_SKILL_RESOURCES: usize = 128;
/// Maximum number of skills returned by one `skills/list` manifest.
pub const MAX_REMOTE_SKILL_MANIFEST_ENTRIES: usize = 256;
/// Maximum serialized size accepted for a manifest or skill-get response.
pub const MAX_REMOTE_SKILL_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

const RESOURCE_URI_PREFIX: &str = "skill://";

/// Errors returned by remote skill operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RemoteSkillError {
    /// Transport/RPC failure.
    #[error("remote skill transport error: {0}")]
    Transport(String),
    /// Malformed or inconsistent remote payload.
    #[error("remote skill payload error: {0}")]
    Payload(String),
    /// Requested skill does not exist on the server.
    #[error("remote skill '{0}' was not found")]
    NotFound(String),
    /// Payload exceeded configured limits.
    #[error("remote skill payload too large: {0}")]
    TooLarge(String),
    /// Execution authorization failed.
    #[error("remote skill permission denied: {0}")]
    PermissionDenied(String),
    /// Resource path/content was rejected.
    #[error("remote skill resource rejected: {0}")]
    ResourceRejected(String),
    /// Execution environment lacks required isolation capabilities.
    #[error("remote skill environment rejected: {0}")]
    Environment(String),
}

/// Identity of the server a skill came from and the pinned draft version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSkillSource {
    /// Server identity recorded by the host/client.
    pub server: String,
    /// Draft contract version used for the exchange.
    pub draft_version: String,
}

/// One auxiliary resource advertised by a remote skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSkillResource {
    /// Relative path inside the skill bundle.
    pub path: String,
    /// Resource URI used with `resources/read`, when supplied by the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// Expected SHA-256 content digest (`sha256:<hex>`), when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Declared size in bytes, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// Media type, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
}

/// Manifest entry from `skills/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSkillManifest {
    /// Server/draft source.
    pub source: RemoteSkillSource,
    /// Skill name.
    pub name: String,
    /// One-line description.
    pub description: String,
    /// Server-declared version.
    pub version: String,
    /// Server-declared content digest, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Declared permissions.
    pub permissions: SkillPermissions,
    /// Declared auxiliary resources.
    #[serde(default)]
    pub resources: Vec<RemoteSkillResource>,
    /// True when the server omitted the new metadata fields (old text transport).
    pub legacy: bool,
}

/// Fully loaded remote skill (body + metadata).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSkill {
    /// Server/draft source.
    pub source: RemoteSkillSource,
    /// Skill name.
    pub name: String,
    /// One-line description.
    pub description: String,
    /// Server-declared version.
    pub version: String,
    /// Computed (or verified server) digest of `body`.
    pub digest: String,
    /// Digest over the skill body digest and sorted resource metadata.
    pub bundle_digest: String,
    /// Declared permissions.
    pub permissions: SkillPermissions,
    /// Markdown body.
    pub body: String,
    /// Declared auxiliary resources.
    #[serde(default)]
    pub resources: Vec<RemoteSkillResource>,
    /// True when the server omitted the new metadata fields.
    pub legacy: bool,
}

/// Content returned by `resources/read` for one skill resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteResourcePayload {
    /// Resource URI returned by the server.
    pub uri: String,
    /// Text content, when present.
    pub text: Option<String>,
    /// Base64 blob content, when present (unsupported by the skill client).
    pub blob_base64: Option<String>,
    /// Media type, when present.
    pub media_type: Option<String>,
}

/// Transport used by [`RemoteSkillClient`] to talk to a remote skill server.
///
/// Transports are responsible for bounding raw response bytes before JSON
/// parsing. The client additionally rejects oversized `Value` trees via a
/// bounded size walk before deserializing manifest/body entries.
#[async_trait]
pub trait RemoteSkillTransport: Send + Sync {
    /// Opt into the URI contract. Stateless transports additionally change
    /// per-request metadata. Custom transports may already implement it.
    fn select_resource_contract(&mut self) {}
    /// Calls `skills/list` and returns the raw JSON result.
    async fn list_skills(&self) -> Result<Value, String>;
    /// Calls `skills/get` for `name` and returns the raw JSON result.
    async fn get_skill(&self, name: &str) -> Result<Value, String>;
    /// Calls `resources/read` for `uri` and returns the first content item.
    async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String>;
}

/// Client that loads, verifies and authorizes remote skills.
pub struct RemoteSkillClient<T: RemoteSkillTransport> {
    transport: T,
    server_id: String,
    draft_version: String,
    resource_scope: Option<String>,
    /// First observed digest for legacy resources (which lack server digests),
    /// so later content changes are still detected.
    legacy_resource_digests: tokio::sync::Mutex<std::collections::BTreeMap<String, String>>,
    /// Optional file used to persist legacy resource digests across client
    /// restarts.
    legacy_digest_path: Option<PathBuf>,
}

impl<T: RemoteSkillTransport> RemoteSkillClient<T> {
    /// Creates a client bound to a server identity.
    pub fn new(transport: T, server_id: impl Into<String>) -> Self {
        Self {
            transport,
            server_id: server_id.into(),
            draft_version: SKILLS_OVER_MCP_DRAFT_VERSION.to_string(),
            resource_scope: None,
            legacy_resource_digests: tokio::sync::Mutex::new(std::collections::BTreeMap::new()),
            legacy_digest_path: None,
        }
    }

    /// Select the URI and resource contract after the host has verified
    /// server discovery. Bind the bundle to the authenticated tenant/subject
    /// and permission scope. This mode never shares or caches responses.
    pub fn with_resource_contract(
        mut self,
        scope: &str,
        version: &str,
    ) -> Result<Self, RemoteSkillError> {
        if scope.trim().is_empty()
            || self.server_id.trim().is_empty()
            || version != SKILLS_OVER_MCP_DRAFT_VERSION
        {
            return Err(RemoteSkillError::Payload(
                "missing identity or unsupported skill contract".into(),
            ));
        }
        self.transport.select_resource_contract();
        self.resource_scope = Some(sha256_hex(scope.as_bytes()));
        self.draft_version = format!("{version}-resources");
        Ok(self)
    }

    /// Persists first-seen digests of legacy resources (which lack server
    /// digests) to `path`, so a rebuilt client still detects content tampering.
    pub fn with_legacy_digest_persistence(
        mut self,
        path: impl Into<PathBuf>,
    ) -> Result<Self, RemoteSkillError> {
        let path = path.into();
        let loaded = match std::fs::read(&path) {
            Ok(bytes) => {
                serde_json::from_slice::<std::collections::BTreeMap<String, String>>(&bytes)
                    .map_err(|error| {
                        RemoteSkillError::Payload(format!(
                            "legacy digest store '{}': {error}",
                            path.display()
                        ))
                    })?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                std::collections::BTreeMap::new()
            }
            Err(error) => {
                return Err(RemoteSkillError::Payload(format!(
                    "legacy digest store '{}': {error}",
                    path.display()
                )))
            }
        };
        *self.legacy_resource_digests.get_mut() = loaded;
        self.legacy_digest_path = Some(path);
        Ok(self)
    }

    async fn pin_legacy_digest(&self, key: &str, digest: &str) -> Result<(), RemoteSkillError> {
        let Some(path) = self.legacy_digest_path.clone() else {
            let mut pinned = self.legacy_resource_digests.lock().await;
            return Self::apply_pin(&mut pinned, key, digest);
        };
        let current = self.legacy_resource_digests.lock().await.clone();
        let key = key.to_string();
        let digest = digest.to_string();
        let merged = tokio::task::spawn_blocking(move || {
            pin_legacy_digest_blocking(&path, &key, &digest, &current)
        })
        .await
        .map_err(|error| RemoteSkillError::Payload(format!("legacy digest task: {error}")))??;
        *self.legacy_resource_digests.lock().await = merged;
        Ok(())
    }

    fn apply_pin(
        pinned: &mut BTreeMap<String, String>,
        key: &str,
        digest: &str,
    ) -> Result<(), RemoteSkillError> {
        match pinned.get(key) {
            Some(expected) if expected != digest => Err(RemoteSkillError::ResourceRejected(
                format!("legacy resource '{key}' changed after first read"),
            )),
            Some(_) => Ok(()),
            None => {
                pinned.insert(key.to_string(), digest.to_string());
                Ok(())
            }
        }
    }

    /// Returns the source identity stamped on loaded skills.
    pub fn source(&self) -> RemoteSkillSource {
        RemoteSkillSource {
            server: self.server_id.clone(),
            draft_version: self.draft_version.clone(),
        }
    }

    pub(crate) fn catalog_scope(&self) -> String {
        sha256_hex(
            serde_json::json!([self.server_id, self.draft_version, self.resource_scope])
                .to_string()
                .as_bytes(),
        )
    }

    /// Lists remote skill manifests without loading bodies.
    pub async fn list_skills(&self) -> Result<Vec<RemoteSkillManifest>, RemoteSkillError> {
        let raw = self
            .transport
            .list_skills()
            .await
            .map_err(RemoteSkillError::Transport)?;
        if self.resource_scope.is_some() {
            check_cache_metadata(&raw)?;
            if raw.get("nextCursor").is_some_and(|v| !v.is_null()) {
                return Err(RemoteSkillError::Payload(
                    "paginated manifests require a paging transport".into(),
                ));
            }
            let list = raw["skills"]
                .as_array()
                .ok_or_else(|| RemoteSkillError::Payload("missing skills".into()))?;
            if list.len() > MAX_REMOTE_SKILL_MANIFEST_ENTRIES {
                return Err(RemoteSkillError::TooLarge("skills".into()));
            }
            let entries = list
                .iter()
                .map(normalize_skill)
                .collect::<Result<Vec<_>, _>>()?;
            return self.parse_manifest(&serde_json::json!({"skills":entries}));
        }
        self.parse_manifest(&raw)
    }

    /// Loads and verifies one remote skill.
    pub async fn get_skill(&self, name: &str) -> Result<RemoteSkill, RemoteSkillError> {
        if let Some(scope) = &self.resource_scope {
            if !safe_skill_name(name) {
                return Err(RemoteSkillError::Payload("unsafe skill name".into()));
            }
            let uri = format!("skill://{name}/SKILL.md");
            let raw = self
                .transport
                .get_skill(&uri)
                .await
                .map_err(RemoteSkillError::Transport)?;
            check_cache_metadata(&raw)?;
            let mut entry = normalize_skill(&raw["skill"])?;
            if raw["skill"]["uri"] != uri {
                return Err(RemoteSkillError::Payload("skill URI mismatch".into()));
            }
            // Validate every declared path before reading even the primary file.
            self.parse_manifest(&serde_json::json!({"skills":[entry]}))?;
            let content = self
                .transport
                .read_resource(&uri)
                .await
                .map_err(RemoteSkillError::Transport)?;
            if content.uri != uri || content.blob_base64.is_some() || content.text.is_none() {
                return Err(RemoteSkillError::ResourceRejected(
                    "expected exact text resource".into(),
                ));
            }
            let text = content.text.unwrap();
            if entry["bodySize"].as_u64() != Some(text.len() as u64) {
                return Err(RemoteSkillError::ResourceRejected(
                    "SKILL.md length mismatch".into(),
                ));
            }
            entry["content"] = Value::String(text);
            let mut skill = self.parse_skill(name, &entry)?;
            skill.bundle_digest = self.scoped_digest(scope, &uri, &skill.bundle_digest);
            // No partially verified bundle may become eligible for execution.
            for file in &skill.resources {
                self.read_resource(&skill, &file.path).await?;
            }
            return Ok(skill);
        }
        let raw = self
            .transport
            .get_skill(name)
            .await
            .map_err(RemoteSkillError::Transport)?;
        self.parse_skill(name, &raw)
    }

    /// Loads a disclosed version without accepting changed metadata, permissions
    /// or bundle resources. Legacy manifests without a digest can still be
    /// accessed with the explicit legacy API.
    pub async fn get_disclosed_skill(
        &self,
        manifest: &RemoteSkillManifest,
    ) -> Result<RemoteSkill, RemoteSkillError> {
        if manifest.source != self.source() || manifest.digest.is_none() || manifest.legacy {
            return Err(RemoteSkillError::PermissionDenied(
                "skill disclosure is unpinned or belongs to another source".into(),
            ));
        }
        let current = self.get_skill(&manifest.name).await?;
        if current.source != manifest.source
            || current.name != manifest.name
            || current.version != manifest.version
            || current.description != manifest.description
            || manifest.digest.as_ref() != Some(&current.digest)
            || current.permissions != manifest.permissions
            || current.resources != manifest.resources
        {
            return Err(RemoteSkillError::PermissionDenied(
                "skill changed after discovery; refresh the available skills".into(),
            ));
        }
        Ok(current)
    }

    /// Reopen a previously verified skill without granting execution.
    /// Use this on resume even for read-only skills. An unavailable version,
    /// changed bundle or different scope must be handled by the host before
    /// any content is inserted into a new model input.
    pub async fn get_pinned_skill(
        &self,
        skill: &RemoteSkill,
    ) -> Result<RemoteSkill, RemoteSkillError> {
        if skill.source != self.source() {
            return Err(RemoteSkillError::PermissionDenied(format!(
                "skill '{}' belongs to another server '{}'",
                skill.name, skill.source.server
            )));
        }
        let current = self.get_skill(&skill.name).await?;
        if current.version != skill.version
            || current.digest != skill.digest
            || current.bundle_digest != skill.bundle_digest
            || current.permissions != skill.permissions
        {
            return Err(RemoteSkillError::PermissionDenied(
                "remote skill content changed after approval; re-evaluate authorization"
                    .to_string(),
            ));
        }
        Ok(current)
    }

    fn scoped_digest(&self, scope: &str, uri: &str, bundle: &str) -> String {
        sha256_hex(
            serde_json::json!([self.server_id, scope, self.draft_version, uri, bundle])
                .to_string()
                .as_bytes(),
        )
    }

    /// Reads a listed resource of `skill`, verifying its path, size and digest.
    pub async fn read_resource(
        &self,
        skill: &RemoteSkill,
        path: &str,
    ) -> Result<Vec<u8>, RemoteSkillError> {
        if skill.source != self.source() {
            return Err(RemoteSkillError::PermissionDenied(format!(
                "skill '{}' belongs to another server '{}'",
                skill.name, skill.source.server
            )));
        }
        if let Some(scope) = &self.resource_scope {
            let digest = compute_bundle_digest(
                &skill.name,
                &skill.version,
                &skill.digest,
                &skill.permissions,
                &skill.resources,
            );
            if self.scoped_digest(scope, &format!("skill://{}/SKILL.md", skill.name), &digest)
                != skill.bundle_digest
            {
                return Err(RemoteSkillError::PermissionDenied(
                    "bundle scope or contents changed".into(),
                ));
            }
        }
        let normalized = safe_remote_path(path)?;
        let resource = skill
            .resources
            .iter()
            .find(|resource| resource.path == normalized)
            .ok_or_else(|| {
                RemoteSkillError::ResourceRejected(format!(
                    "resource '{path}' is not listed by remote skill '{}'",
                    skill.name
                ))
            })?;
        let uri = resource.uri.clone().unwrap_or_else(|| {
            format!(
                "{RESOURCE_URI_PREFIX}{}/{}",
                skill.name.as_str(),
                resource.path
            )
        });
        if self.resource_scope.is_some() && uri != format!("skill://{}/{}", skill.name, normalized)
        {
            return Err(RemoteSkillError::ResourceRejected(
                "resource URI no longer matches its approved path".into(),
            ));
        }
        let payload = self
            .transport
            .read_resource(&uri)
            .await
            .map_err(RemoteSkillError::Transport)?;
        if payload.uri != uri || (self.resource_scope.is_some() && payload.blob_base64.is_some()) {
            return Err(RemoteSkillError::ResourceRejected(format!(
                "resource '{path}' payload URI '{}' does not match requested URI '{uri}'",
                payload.uri
            )));
        }
        if payload.blob_base64.is_some() && payload.text.is_none() {
            return Err(RemoteSkillError::ResourceRejected(format!(
                "resource '{path}' is a binary blob; only text resources are supported"
            )));
        }
        let text = payload.text.ok_or_else(|| {
            RemoteSkillError::ResourceRejected(format!(
                "resource '{path}' returned neither text nor blob content"
            ))
        })?;
        let bytes = text.into_bytes();
        if bytes.len() > MAX_REMOTE_SKILL_RESOURCE_BYTES {
            return Err(RemoteSkillError::TooLarge(format!(
                "resource '{path}' is {} bytes (limit {MAX_REMOTE_SKILL_RESOURCE_BYTES})",
                bytes.len()
            )));
        }
        if let Some(declared_size) = resource.size {
            if bytes.len() as u64 != declared_size {
                return Err(RemoteSkillError::ResourceRejected(format!(
                    "resource '{path}' size mismatch: declared {declared_size}, got {}",
                    bytes.len()
                )));
            }
        }
        let actual = sha256_hex(&bytes);
        if let Some(expected) = &resource.digest {
            if expected != &actual {
                return Err(RemoteSkillError::ResourceRejected(format!(
                    "resource '{path}' digest mismatch: expected {expected}, got {actual}"
                )));
            }
        } else {
            // Legacy resources carry no server digest: pin the first observed
            // digest (optionally persisted) so later tampering is rejected.
            let key = format!("{}|{}|{}", self.server_id, skill.name, resource.path);
            self.pin_legacy_digest(&key, &actual).await?;
        }
        Ok(bytes)
    }

    /// Authorizes execution of a remote skill.
    ///
    /// Re-fetches the skill from the server so server-side content changes
    /// after approval/load are rejected. The approval must match the current
    /// content digest (and bundle digest when supplied).
    pub async fn authorize_execution(
        &self,
        skill: &RemoteSkill,
        approval: &SkillExecutionApproval,
    ) -> Result<(), RemoteSkillError> {
        self.authorize_execution_current(skill, approval)
            .await
            .map(|_| ())
    }

    async fn authorize_execution_current(
        &self,
        skill: &RemoteSkill,
        approval: &SkillExecutionApproval,
    ) -> Result<RemoteSkill, RemoteSkillError> {
        let current = self.get_pinned_skill(skill).await?;
        if approval.digest != current.digest || approval.digest != skill.digest {
            return Err(RemoteSkillError::PermissionDenied(
                "approval digest does not match the current remote skill content".to_string(),
            ));
        }
        if self.resource_scope.is_some() && approval.bundle_digest.is_none() {
            return Err(RemoteSkillError::PermissionDenied(
                "resource mode requires a scoped bundle digest".into(),
            ));
        }
        if let Some(expected) = &approval.bundle_digest {
            if expected != &current.bundle_digest || expected != &skill.bundle_digest {
                return Err(RemoteSkillError::PermissionDenied(
                    "approval bundle digest does not match the current remote skill bundle"
                        .to_string(),
                ));
            }
        }
        if current.permissions.scripts && (!approval.scripts_allowed || !approval.sandboxed) {
            return Err(RemoteSkillError::PermissionDenied(
                "remote skill scripts require explicit approval and an isolated execution environment"
                    .to_string(),
            ));
        }
        if current.permissions.network && !approval.network_allowed {
            return Err(RemoteSkillError::PermissionDenied(
                "remote skill requires network access that is not authorized".to_string(),
            ));
        }
        // Legacy resources carry no server digest; read/verify them now so an
        // already-pinned digest is checked (or the first digest is recorded)
        // before authorization succeeds.
        for resource in &current.resources {
            if resource.digest.is_none() {
                self.read_resource(&current, &resource.path).await?;
            }
        }
        Ok(current)
    }

    /// Executes a digest-pinned script from the approved bundle.
    ///
    /// Supply `bash` with exactly one argument, a listed `scripts/*.sh` path.
    /// The isolated environment must provide a trusted `/bin/bash`. It receives
    /// the verified script text directly, never a workspace file name.
    pub async fn run_script(
        &self,
        env: &dyn ExecutionEnvironment,
        handle: &EnvironmentHandle,
        skill: &RemoteSkill,
        approval: &SkillExecutionApproval,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, RemoteSkillError> {
        // Authorize and validate capabilities against the *current* server
        // definition, not a possibly stale previously-loaded skill object.
        let current = self.authorize_execution_current(skill, approval).await?;
        if !current.permissions.scripts {
            return Err(RemoteSkillError::PermissionDenied(format!(
                "remote skill '{}' does not declare script execution permission",
                current.name
            )));
        }
        verify_script_environment(&current, env.capabilities())?;
        verify_script_environment(&current, handle.capabilities)?;
        if approval.bundle_digest.is_none() {
            return Err(RemoteSkillError::PermissionDenied(
                "script execution requires an approved bundle digest".into(),
            ));
        }
        let path = match (command.program.as_str(), command.args.as_slice()) {
            ("bash", [path]) if path.starts_with("scripts/") && path.ends_with(".sh") => path,
            _ => {
                return Err(RemoteSkillError::PermissionDenied(
                    "expected bash with a single scripts/*.sh resource path".into(),
                ))
            }
        };
        if !current
            .resources
            .iter()
            .any(|resource| resource.path == *path && resource.digest.is_some())
        {
            return Err(RemoteSkillError::ResourceRejected(
                "script must be listed with a content digest in the approved bundle".into(),
            ));
        }
        let script = String::from_utf8(self.read_resource(&current, path).await?)
            .map_err(|_| RemoteSkillError::ResourceRejected("script requires UTF-8".into()))?;
        if script.contains('\0') {
            return Err(RemoteSkillError::ResourceRejected(
                "script contains NUL".into(),
            ));
        }
        // Privileged mode ignores BASH_ENV, imported functions and shell options.
        let mut verified = EnvironmentCommand::new("/bin/bash")
            .arg("--noprofile")
            .arg("--norc")
            .arg("-p")
            .arg("-c")
            .arg("--")
            .arg(script);
        verified.timeout_ms = command.timeout_ms;
        env.execute(handle, &verified)
            .await
            .map_err(|error| RemoteSkillError::Environment(error.to_string()))
    }

    fn parse_manifest(&self, raw: &Value) -> Result<Vec<RemoteSkillManifest>, RemoteSkillError> {
        if json_size_exceeds(raw, MAX_REMOTE_SKILL_RESPONSE_BYTES) {
            return Err(RemoteSkillError::TooLarge(format!(
                "skills/list response exceeds limit {MAX_REMOTE_SKILL_RESPONSE_BYTES} bytes"
            )));
        }
        let entries = raw
            .get("skills")
            .and_then(Value::as_array)
            .or_else(|| raw.as_array())
            .ok_or_else(|| {
                RemoteSkillError::Payload(
                    "skills/list response must be an array or contain a 'skills' array".to_string(),
                )
            })?;
        if entries.len() > MAX_REMOTE_SKILL_MANIFEST_ENTRIES {
            return Err(RemoteSkillError::TooLarge(format!(
                "skills/list returned {} entries (limit {MAX_REMOTE_SKILL_MANIFEST_ENTRIES})",
                entries.len()
            )));
        }
        let mut manifests = Vec::with_capacity(entries.len());
        let mut seen = BTreeSet::new();
        for entry in entries {
            let parsed: RawManifestEntry = serde_json::from_value(entry.clone())
                .map_err(|error| RemoteSkillError::Payload(format!("manifest entry: {error}")))?;
            let name = parsed.name.trim().to_string();
            if !safe_skill_name(&name) {
                return Err(RemoteSkillError::Payload(format!(
                    "manifest skill name '{name}' must be a safe identifier"
                )));
            }
            if !seen.insert(name.clone()) {
                return Err(RemoteSkillError::Payload(format!(
                    "duplicate remote skill '{name}' in manifest"
                )));
            }
            let legacy = parsed.digest.is_none();
            let digest = match parsed.digest {
                Some(digest) => Some(validate_digest(&digest, "skill")?),
                None => None,
            };
            let permissions = parse_permissions(parsed.permissions.as_ref())?;
            let resources = validate_resources(parsed.resources, legacy, &name)?;
            manifests.push(RemoteSkillManifest {
                source: self.source(),
                name,
                description: parsed.description.unwrap_or_default(),
                version: parsed.version.unwrap_or_else(default_version),
                digest,
                permissions,
                resources,
                legacy,
            });
        }
        Ok(manifests)
    }

    fn parse_skill(
        &self,
        requested_name: &str,
        raw: &Value,
    ) -> Result<RemoteSkill, RemoteSkillError> {
        if json_size_exceeds(raw, MAX_REMOTE_SKILL_RESPONSE_BYTES) {
            return Err(RemoteSkillError::TooLarge(format!(
                "skills/get response for '{requested_name}' exceeds limit {MAX_REMOTE_SKILL_RESPONSE_BYTES} bytes"
            )));
        }
        let parsed: RawSkillBody = serde_json::from_value(raw.clone()).map_err(|error| {
            RemoteSkillError::Payload(format!("skills/get for '{requested_name}': {error}"))
        })?;
        let name = parsed.name.trim().to_string();
        if !safe_skill_name(&name) || name != requested_name {
            return Err(RemoteSkillError::Payload(format!(
                "skills/get returned skill '{name}' for requested '{requested_name}'"
            )));
        }
        if parsed.content.len() > MAX_REMOTE_SKILL_BODY_BYTES {
            return Err(RemoteSkillError::TooLarge(format!(
                "skill '{name}' body is {} bytes (limit {MAX_REMOTE_SKILL_BODY_BYTES})",
                parsed.content.len()
            )));
        }
        let computed_digest = sha256_hex(parsed.content.as_bytes());
        let legacy = parsed.digest.is_none();
        if let Some(digest) = &parsed.digest {
            let digest = validate_digest(digest, "skill")?;
            if digest != computed_digest {
                return Err(RemoteSkillError::Payload(format!(
                    "skill '{name}' digest mismatch: server {digest}, computed {computed_digest}"
                )));
            }
        }
        let permissions = parse_permissions(parsed.permissions.as_ref())?;
        let resources = validate_resources(parsed.resources, legacy, &name)?;
        let version = parsed.version.unwrap_or_else(default_version);
        let bundle_digest =
            compute_bundle_digest(&name, &version, &computed_digest, &permissions, &resources);
        Ok(RemoteSkill {
            source: self.source(),
            name,
            description: parsed.description.unwrap_or_default(),
            version,
            digest: computed_digest,
            bundle_digest,
            permissions,
            body: parsed.content,
            resources,
            legacy,
        })
    }
}

/// Verifies that an environment declares the isolation needed by `skill`.
pub fn verify_script_environment(
    skill: &RemoteSkill,
    capabilities: EnvironmentCapabilities,
) -> Result<(), RemoteSkillError> {
    if !skill.permissions.scripts {
        return Err(RemoteSkillError::PermissionDenied(format!(
            "skill '{}' does not declare script execution permission",
            skill.name
        )));
    }
    if !capabilities.file_isolation || !capabilities.resource_limits {
        return Err(RemoteSkillError::Environment(
            "script execution requires file isolation and enforced resource limits; a plain local subprocess is not a sandbox"
                .to_string(),
        ));
    }
    if skill.permissions.network && !capabilities.network_control {
        return Err(RemoteSkillError::Environment(
            "skill requires network access but the execution environment cannot control egress"
                .to_string(),
        ));
    }
    Ok(())
}

/// Stateless MCP client transport for remote skills.
///
/// Uses `skills/list`, `skills/get` and `resources/read` over the existing
/// [`lc_mcp::StatelessMcpClient`] transport. Requires the `remote-skills`
/// feature (which enables the optional `lc-mcp` dependency).
#[cfg(feature = "remote-skills")]
pub struct StatelessMcpSkillTransport {
    resource_contract: bool,
    client: lc_mcp::StatelessMcpClient,
    server_id: String,
}

#[cfg(feature = "remote-skills")]
impl StatelessMcpSkillTransport {
    /// Wraps a stateless MCP client with a host-assigned server identity.
    pub fn new(client: lc_mcp::StatelessMcpClient, server_id: impl Into<String>) -> Self {
        Self {
            resource_contract: false,
            client,
            server_id: server_id.into(),
        }
    }

    async fn read(&self, method: &str, params: Option<Value>) -> Result<Value, String> {
        if self.resource_contract {
            self.client
                .read_skill_extension(method, params.unwrap_or_else(|| serde_json::json!({})))
                .await
        } else {
            self.client.send(method, params).await
        }
        .map_err(|error| error.to_string())
    }

    /// Server identity recorded on loaded skills.
    pub fn server_id(&self) -> &str {
        &self.server_id
    }
}

#[cfg(feature = "remote-skills")]
#[async_trait]
impl RemoteSkillTransport for StatelessMcpSkillTransport {
    fn select_resource_contract(&mut self) {
        self.resource_contract = true;
    }
    async fn list_skills(&self) -> Result<Value, String> {
        self.read("skills/list", None).await
    }
    async fn get_skill(&self, name: &str) -> Result<Value, String> {
        let params = if self.resource_contract {
            serde_json::json!({"uri":name})
        } else {
            serde_json::json!({"name":name})
        };
        self.read("skills/get", Some(params)).await
    }
    async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String> {
        let result = self
            .read("resources/read", Some(serde_json::json!({"uri":uri})))
            .await?;
        let contents = result
            .get("contents")
            .and_then(Value::as_array)
            .ok_or_else(|| "resources/read response missing 'contents'".to_string())?;
        if contents.len() != 1 {
            return Err("expected one resource per URI".into());
        }
        let first = contents
            .first()
            .ok_or_else(|| "resources/read returned no contents".to_string())?;
        Ok(RemoteResourcePayload {
            uri: first
                .get("uri")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing resource URI".to_string())?
                .to_string(),
            text: first
                .get("text")
                .and_then(Value::as_str)
                .map(str::to_string),
            blob_base64: first
                .get("blob")
                .and_then(Value::as_str)
                .map(str::to_string),
            media_type: first
                .get("mimeType")
                .or_else(|| first.get("mediaType"))
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    }
}

fn check_cache_metadata(raw: &Value) -> Result<(), RemoteSkillError> {
    if json_size_exceeds(raw, MAX_REMOTE_SKILL_RESPONSE_BYTES) {
        return Err(RemoteSkillError::TooLarge("skill metadata".into()));
    }
    if raw["resultType"] != "complete"
        || !raw["ttlMs"].is_u64()
        || !matches!(raw["cacheScope"].as_str(), Some("private" | "public"))
    {
        return Err(RemoteSkillError::Payload(
            "invalid cache metadata or incomplete result".into(),
        ));
    }
    Ok(())
}

fn normalize_skill(entry: &Value) -> Result<Value, RemoteSkillError> {
    let invalid = || RemoteSkillError::Payload("invalid or dynamic URI skill manifest".into());
    let meta = &entry["frontmatter"];
    let name = meta["name"]
        .as_str()
        .filter(|n| safe_skill_name(n))
        .ok_or_else(invalid)?;
    let prefix = format!("skill://{name}/");
    if entry["uri"] != format!("{prefix}SKILL.md") || !meta["description"].is_string() {
        return Err(invalid());
    }
    let files = entry["resources"].as_array().ok_or_else(invalid)?;
    if files.len() > MAX_REMOTE_SKILL_RESOURCES + 1 {
        return Err(invalid());
    }
    let mut body = None;
    let mut extra = Vec::new();
    for file in files {
        let uri = file["uri"].as_str().ok_or_else(invalid)?;
        let path = uri.strip_prefix(&prefix).ok_or_else(invalid)?;
        if path.contains(['%', '?', '#', '\\']) || safe_remote_path(path)? != path {
            return Err(invalid());
        }
        let digest = validate_digest(file["digest"].as_str().ok_or_else(invalid)?, path)?;
        let size = file["size"]
            .as_u64()
            .filter(|n| *n <= MAX_REMOTE_SKILL_RESOURCE_BYTES as u64)
            .ok_or_else(invalid)?;
        if path == "SKILL.md" {
            if body.replace((digest, size)).is_some() {
                return Err(invalid());
            }
        } else {
            extra.push(serde_json::json!({"path":path,"uri":uri,"digest":digest,"size":size}));
        }
    }
    let (digest, size) = body.ok_or_else(invalid)?;
    let version = match meta.get("version") {
        Some(value) => value
            .as_str()
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(invalid)?,
        None => &digest,
    };
    Ok(
        serde_json::json!({"name":name,"description":meta["description"],"version":version,
        "digest":digest,"bodySize":size,"permissions":meta["permissions"],"resources":extra}),
    )
}

fn json_size_exceeds(value: &Value, limit: usize) -> bool {
    fn walk(value: &Value, total: &mut usize, limit: usize) -> bool {
        let add = |total: &mut usize, amount: usize| -> bool {
            *total = total.saturating_add(amount);
            *total > limit
        };
        match value {
            Value::Null | Value::Bool(_) => add(total, 4),
            Value::Number(_) => add(total, 16),
            Value::String(text) => add(total, text.len().saturating_add(2)),
            Value::Array(items) => {
                if add(total, 2) {
                    return true;
                }
                items.iter().any(|item| walk(item, total, limit))
            }
            Value::Object(map) => {
                if add(total, 2) {
                    return true;
                }
                map.iter().any(|(key, item)| {
                    add(total, key.len().saturating_add(3)) || walk(item, total, limit)
                })
            }
        }
    }
    let mut total = 0usize;
    walk(value, &mut total, limit)
}

#[derive(Debug, Deserialize)]
struct RawManifestEntry {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    permissions: Option<Value>,
    #[serde(default)]
    resources: Vec<RawResource>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawResource {
    path: String,
    #[serde(default)]
    uri: Option<String>,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    size: Option<u64>,
    #[serde(
        default,
        rename = "mediaType",
        alias = "media_type",
        alias = "mimeType"
    )]
    media_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawSkillBody {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    version: Option<String>,
    content: String,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    permissions: Option<Value>,
    #[serde(default)]
    resources: Vec<RawResource>,
}

fn default_version() -> String {
    "1".to_string()
}

fn validate_digest(digest: &str, label: &str) -> Result<String, RemoteSkillError> {
    let digest = digest.trim();
    let Some(hex) = digest.strip_prefix("sha256:") else {
        return Err(RemoteSkillError::Payload(format!(
            "{label} digest must use the 'sha256:<hex>' format"
        )));
    };
    if hex.len() != 64 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(RemoteSkillError::Payload(format!(
            "{label} digest has an invalid sha256 hex value"
        )));
    }
    Ok(digest.to_ascii_lowercase())
}

fn parse_permissions(value: Option<&Value>) -> Result<SkillPermissions, RemoteSkillError> {
    let Some(value) = value else {
        return Ok(SkillPermissions::default());
    };
    if value.is_null() {
        return Ok(SkillPermissions::default());
    }
    let Some(map) = value.as_object() else {
        return Err(RemoteSkillError::Payload(
            "permissions must be an object".to_string(),
        ));
    };
    let mut permissions = SkillPermissions::default();
    for (key, value) in map {
        let Some(enabled) = value.as_bool() else {
            return Err(RemoteSkillError::Payload(format!(
                "permission '{key}' must be a boolean"
            )));
        };
        match key.as_str() {
            "network" => permissions.network = enabled,
            "scripts" => permissions.scripts = enabled,
            other => {
                return Err(RemoteSkillError::Payload(format!(
                    "unknown remote skill permission '{other}'"
                )))
            }
        }
    }
    Ok(permissions)
}

fn safe_skill_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn safe_remote_path(path: &str) -> Result<String, RemoteSkillError> {
    let trimmed = path.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains(':')
        || trimmed.chars().any(char::is_control)
        || trimmed
            .split(['/', '\\'])
            .any(|component| component.is_empty() || component == ".." || component == ".")
    {
        return Err(RemoteSkillError::ResourceRejected(format!(
            "resource path '{path}' is not a safe relative path"
        )));
    }
    Ok(trimmed.replace('\\', "/"))
}

fn validate_resources(
    raw: Vec<RawResource>,
    legacy: bool,
    skill_name: &str,
) -> Result<Vec<RemoteSkillResource>, RemoteSkillError> {
    if raw.len() > MAX_REMOTE_SKILL_RESOURCES {
        return Err(RemoteSkillError::TooLarge(format!(
            "skill declares {} resources (limit {MAX_REMOTE_SKILL_RESOURCES})",
            raw.len()
        )));
    }
    let mut resources = Vec::with_capacity(raw.len());
    let mut seen = BTreeSet::new();
    for resource in raw {
        let path = safe_remote_path(&resource.path)?;
        if !seen.insert(path.clone()) {
            return Err(RemoteSkillError::Payload(format!(
                "duplicate resource path '{path}'"
            )));
        }
        if let Some(size) = resource.size {
            if size > MAX_REMOTE_SKILL_RESOURCE_BYTES as u64 {
                return Err(RemoteSkillError::TooLarge(format!(
                    "resource '{path}' exceeds {MAX_REMOTE_SKILL_RESOURCE_BYTES} bytes"
                )));
            }
        }
        if let Some(uri) = &resource.uri {
            let namespace = format!("{RESOURCE_URI_PREFIX}{skill_name}/");
            let suffix_matches = uri.strip_prefix(&namespace) == Some(path.as_str());
            if !suffix_matches || uri.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(RemoteSkillError::ResourceRejected(format!(
                    "resource '{path}' URI must equal '{namespace}{path}'"
                )));
            }
        }
        let digest = match resource.digest {
            Some(digest) => Some(validate_digest(&digest, &format!("resource '{path}'"))?),
            None if legacy => None,
            None => {
                return Err(RemoteSkillError::Payload(format!(
                    "resource '{path}' is missing its digest; non-legacy remote skills must declare resource digests"
                )))
            }
        };
        resources.push(RemoteSkillResource {
            path,
            uri: resource.uri,
            digest,
            size: resource.size,
            media_type: resource.media_type,
        });
    }
    resources.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(resources)
}

fn compute_bundle_digest(
    name: &str,
    version: &str,
    body_digest: &str,
    permissions: &SkillPermissions,
    resources: &[RemoteSkillResource],
) -> String {
    let mut input = format!(
        "skill\0{name}\0{version}\0{body_digest}\nperm\0scripts={}\0network={}\n",
        permissions.scripts, permissions.network
    );
    for resource in resources {
        input.push_str("res\0");
        input.push_str(&resource.path);
        input.push('\0');
        input.push_str(resource.digest.as_deref().unwrap_or(""));
        input.push('\0');
        input.push_str(&resource.size.unwrap_or(0).to_string());
        input.push('\n');
    }
    sha256_hex(input.as_bytes())
}

/// Blocking helper for legacy digest pinning: acquires a cross-process file
/// lock, merges the on-disk map (rejecting conflicts instead of overwriting
/// another process's pins), pins `key`, and atomically rewrites the file.
fn pin_legacy_digest_blocking(
    path: &std::path::Path,
    key: &str,
    digest: &str,
    current: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, RemoteSkillError> {
    let mut pinned = current.clone();
    let lock_path = path.with_extension("json.lock");
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|error| {
            RemoteSkillError::Payload(format!(
                "legacy digest lock '{}': {error}",
                lock_path.display()
            ))
        })?;
    let started = Instant::now();
    loop {
        match FileExt::try_lock(&lock_file) {
            Ok(()) => break,
            Err(TryLockError::WouldBlock) => {
                if started.elapsed() > Duration::from_secs(5) {
                    return Err(RemoteSkillError::Payload(format!(
                        "timed out acquiring legacy digest lock '{}'",
                        lock_path.display()
                    )));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(TryLockError::Error(error)) => {
                return Err(RemoteSkillError::Payload(format!(
                    "legacy digest lock '{}': {error}",
                    lock_path.display()
                )));
            }
        }
    }
    let result = (|| -> Result<BTreeMap<String, String>, RemoteSkillError> {
        if let Ok(bytes) = std::fs::read(path) {
            let disk: BTreeMap<String, String> =
                serde_json::from_slice(&bytes).map_err(|error| {
                    RemoteSkillError::Payload(format!(
                        "legacy digest store '{}': {error}",
                        path.display()
                    ))
                })?;
            for (disk_key, disk_digest) in disk {
                match pinned.get(&disk_key) {
                    Some(expected) if expected != &disk_digest => {
                        if disk_key == key {
                            return Err(RemoteSkillError::ResourceRejected(format!(
                                "legacy resource '{key}' changed after first read"
                            )));
                        }
                        return Err(RemoteSkillError::ResourceRejected(format!(
                            "legacy digest conflict for '{disk_key}' between memory and disk"
                        )));
                    }
                    Some(_) => {}
                    None => {
                        pinned.insert(disk_key, disk_digest);
                    }
                }
            }
        }
        match pinned.get(key) {
            Some(expected) if expected != digest => {
                return Err(RemoteSkillError::ResourceRejected(format!(
                    "legacy resource '{key}' changed after first read"
                )));
            }
            Some(_) => return Ok(pinned),
            None => {}
        }
        pinned.insert(key.to_string(), digest.to_string());
        let bytes = serde_json::to_vec_pretty(&pinned).map_err(|error| {
            RemoteSkillError::Payload(format!("encode legacy digest store: {error}"))
        })?;
        let temp = path.with_extension(format!(
            "json.{}.{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        let persisted = (|| -> Result<(), std::io::Error> {
            use std::io::Write as _;
            let mut file = std::fs::File::create(&temp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            std::fs::rename(&temp, path)?;
            Ok(())
        })();
        if let Err(error) = persisted {
            return Err(RemoteSkillError::Payload(format!(
                "legacy digest store '{}': {error}",
                path.display()
            )));
        }
        Ok(pinned)
    })();
    let _ = FileExt::unlock(&lock_file);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_env::{EnvironmentState, WorkspaceManifest};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    struct FakeTransport {
        skills: Mutex<BTreeMap<String, Value>>,
        resources: Mutex<BTreeMap<String, RemoteResourcePayload>>,
    }

    impl FakeTransport {
        fn new() -> Self {
            Self {
                skills: Mutex::new(BTreeMap::new()),
                resources: Mutex::new(BTreeMap::new()),
            }
        }

        fn add_skill(&self, manifest: Value, body: Value) {
            let name = manifest["name"].as_str().unwrap().to_string();
            self.skills
                .lock()
                .unwrap()
                .insert(format!("manifest:{name}"), manifest);
            self.skills
                .lock()
                .unwrap()
                .insert(format!("body:{name}"), body);
        }

        fn add_resource(&self, uri: &str, text: &str) {
            self.resources.lock().unwrap().insert(
                uri.to_string(),
                RemoteResourcePayload {
                    uri: uri.to_string(),
                    text: Some(text.to_string()),
                    blob_base64: None,
                    media_type: Some("text/plain".to_string()),
                },
            );
        }
    }

    #[async_trait]
    impl RemoteSkillTransport for FakeTransport {
        async fn list_skills(&self) -> Result<Value, String> {
            let skills = self
                .skills
                .lock()
                .unwrap()
                .iter()
                .filter(|(key, _)| key.starts_with("manifest:"))
                .map(|(_, value)| value.clone())
                .collect::<Vec<_>>();
            Ok(serde_json::json!({ "skills": skills }))
        }

        async fn get_skill(&self, name: &str) -> Result<Value, String> {
            self.skills
                .lock()
                .unwrap()
                .get(&format!("body:{name}"))
                .cloned()
                .ok_or_else(|| format!("not found: {name}"))
        }

        async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String> {
            self.resources
                .lock()
                .unwrap()
                .get(uri)
                .cloned()
                .ok_or_else(|| format!("resource not found: {uri}"))
        }
    }

    fn body_digest(text: &str) -> String {
        sha256_hex(text.as_bytes())
    }

    fn remote_skill_body(name: &str, version: &str, content: &str, extra: Value) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("name".to_string(), Value::String(name.to_string()));
        map.insert("version".to_string(), Value::String(version.to_string()));
        map.insert("content".to_string(), Value::String(content.to_string()));
        map.insert("digest".to_string(), Value::String(body_digest(content)));
        map.insert("description".to_string(), Value::String("desc".to_string()));
        if let Some(extra) = extra.as_object() {
            for (key, value) in extra {
                map.insert(key.clone(), value.clone());
            }
        }
        Value::Object(map)
    }

    fn add_full_skill(transport: &FakeTransport, script: &str) {
        let content = "# Skill\n\nUse the script.";
        let digest = body_digest(content);
        let resource_digest = sha256_hex(script.as_bytes());
        let resources = serde_json::json!([{
            "path": "scripts/run.sh",
            "uri": "skill://reader/scripts/run.sh",
            "digest": resource_digest,
            "size": script.len(),
            "mediaType": "text/x-shellscript"
        }]);
        let permissions = serde_json::json!({"network": false, "scripts": true});
        let manifest = serde_json::json!({
            "name": "reader",
            "description": "Reads things",
            "version": "2",
            "digest": digest,
            "permissions": permissions,
            "resources": resources,
        });
        let body = remote_skill_body(
            "reader",
            "2",
            content,
            serde_json::json!({
                "permissions": permissions,
                "resources": resources,
            }),
        );
        transport.add_skill(manifest, body);
        transport.add_resource("skill://reader/scripts/run.sh", script);
    }

    #[tokio::test]
    async fn mixed_catalog_loads_only_pinned_selections_for_owner() {
        use crate::skill_catalog::{SelectedSkill, SkillCatalog, SkillReader, SkillSource};
        use lc_core::identity::Principal;
        use lc_core::tools::BaseTool;

        let directory = tempfile::tempdir().unwrap();
        let local = directory.path().join("local");
        std::fs::create_dir(&local).unwrap();
        let local_file = local.join("SKILL.md");
        std::fs::write(
            &local_file,
            "---\nname: local\ndescription: Local tool\n---\nLocal body",
        )
        .unwrap();
        let transport = FakeTransport::new();
        let body = remote_skill_body(
            "catalog",
            "1",
            "Remote body",
            serde_json::json!({"permissions":{"scripts":false,"network":false}}),
        );
        let manifest = serde_json::json!({
            "name":"catalog","version":"1","description":"desc","digest":body["digest"],
            "permissions":{"scripts":false,"network":false},
        });
        transport.add_skill(manifest.clone(), body);
        let client = std::sync::Arc::new(RemoteSkillClient::new(transport, "fixture"));
        let owner = Principal::new("tenant", "owner");
        let readers =
            SkillReader::discover(owner.clone(), Some(directory.path()), Some(client.clone()))
                .await
                .unwrap();
        assert_eq!(readers.len(), 2);
        for reader in &readers {
            assert!(!reader.identity().2.is_empty());
            assert!(reader.run("{}".into()).await.unwrap().contains("body"));
        }
        let other = Principal::new("tenant", "other");
        let catalog =
            SkillCatalog::new(owner.clone(), Some(directory.path()), Some(&client)).unwrap();
        let selections = catalog.discover(&owner).await.unwrap();
        assert_eq!(selections.len(), 2);
        let remote = selections
            .iter()
            .find(|s| s.source() == SkillSource::Mcp)
            .unwrap();
        let local = selections
            .iter()
            .find(|s| s.source() == SkillSource::Local)
            .unwrap();
        assert!(matches!(
            catalog.load(&owner, remote).await.unwrap(),
            SelectedSkill::Mcp(_)
        ));
        assert!(matches!(
            catalog.load(&owner, local).await.unwrap(),
            SelectedSkill::Local(_)
        ));
        assert!(catalog.discover(&other).await.is_err());
        assert!(catalog.load(&other, remote).await.is_err());
        std::fs::write(
            &local_file,
            "---\nname: local\ndescription: Local tool\n---\nNew content",
        )
        .unwrap();
        assert!(catalog.load(&owner, local).await.is_err());
        client.transport.add_skill(
            manifest,
            remote_skill_body(
                "catalog",
                "1",
                "Changed body",
                serde_json::json!({"permissions":{"scripts":false,"network":false}}),
            ),
        );
        assert!(catalog.load(&owner, remote).await.is_err());
        for reader in &readers {
            assert!(reader.run("{}".into()).await.is_err());
        }
    }

    fn scoped(scope: &str, script: &str) -> RemoteSkillClient<FakeTransport> {
        let t = FakeTransport::new();
        let uri = "skill://reader/SKILL.md";
        let script_uri = "skill://reader/scripts/run.sh";
        let entry = serde_json::json!({"uri":uri,"frontmatter":{"name":"reader","description":"Read","permissions":{"scripts":true}},
            "resources":[{"uri":uri,"digest":body_digest("body"),"size":4},{"uri":script_uri,"digest":body_digest(script),"size":script.len()}]});
        let get = serde_json::json!({"skill":entry,"ttlMs":0,"cacheScope":"private","resultType":"complete"});
        t.skills.lock().unwrap().insert(format!("body:{uri}"), get);
        t.add_resource(uri, "body");
        t.add_resource(script_uri, script);
        RemoteSkillClient::new(t, "same-server")
            .with_resource_contract(scope, SKILLS_OVER_MCP_DRAFT_VERSION)
            .unwrap()
    }
    #[tokio::test]
    async fn uri_bundle_is_bound_to_scope_manifest_and_live_resource_bytes() {
        let a = scoped("tenant-a", "echo 1");
        let skill = a.get_skill("reader").await.unwrap();
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            bundle_digest: Some(skill.bundle_digest.clone()),
            scripts_allowed: true,
            network_allowed: false,
            sandboxed: true,
        };
        a.authorize_execution(&skill, &approval).await.unwrap();
        let saved: RemoteSkill =
            serde_json::from_slice(&serde_json::to_vec(&skill).unwrap()).unwrap();
        assert_eq!(
            scoped("tenant-a", "echo 1")
                .get_pinned_skill(&saved)
                .await
                .unwrap(),
            saved
        );
        let b = scoped("tenant-b", "echo 1");
        assert!(b.get_pinned_skill(&saved).await.is_err());
        let other = b.get_skill("reader").await.unwrap();
        assert_ne!(skill.bundle_digest, other.bundle_digest);
        assert!(b.read_resource(&skill, "scripts/run.sh").await.is_err());
        assert!(b.authorize_execution(&other, &approval).await.is_err());
        let changed = scoped("tenant-a", "echo 2");
        assert!(changed.get_pinned_skill(&saved).await.is_err());
        assert!(changed
            .authorize_execution(&skill, &approval)
            .await
            .is_err());
        a.transport
            .add_resource("skill://reader/scripts/run.sh", "echo 3");
        assert!(a.get_skill("reader").await.is_err());
        a.transport.add_resource("skill://reader/SKILL.md", "fake");
        assert!(a.get_skill("reader").await.is_err());
        assert!(a.with_resource_contract("tenant", "unrecognized").is_err());
    }

    #[tokio::test]
    async fn uri_mode_rejects_dynamic_out_of_scope_and_missing_files() {
        let client = scoped("tenant", "echo 1");
        client
            .transport
            .resources
            .lock()
            .unwrap()
            .remove("skill://reader/scripts/run.sh");
        assert!(client.get_skill("reader").await.is_err());
        let mut raw = client
            .transport
            .get_skill("skill://reader/SKILL.md")
            .await
            .unwrap();
        raw["skill"]["resources"][1]["uri"] = "skill://reader/%2e%2e/run.sh".into();
        assert!(normalize_skill(&raw["skill"]).is_err());
        raw["skill"]["resources"] = "dynamic".into();
        assert!(normalize_skill(&raw["skill"]).is_err());
    }

    #[tokio::test]
    async fn list_and_get_record_source_version_digest_permissions_and_resources() {
        let transport = FakeTransport::new();
        add_full_skill(&transport, "echo v1");
        let client = RemoteSkillClient::new(transport, "server-a");

        let manifests = client.list_skills().await.unwrap();
        assert_eq!(manifests.len(), 1);
        let manifest = &manifests[0];
        assert_eq!(manifest.source.server, "server-a");
        assert_eq!(manifest.source.draft_version, SKILLS_OVER_MCP_DRAFT_VERSION);
        assert_eq!(manifest.name, "reader");
        assert_eq!(manifest.version, "2");
        assert!(manifest.digest.is_some());
        assert!(manifest.permissions.scripts);
        assert_eq!(manifest.resources.len(), 1);
        assert!(!manifest.legacy);

        let skill = client.get_skill("reader").await.unwrap();
        assert_eq!(skill.version, "2");
        assert_eq!(skill.digest, body_digest("# Skill\n\nUse the script."));
        assert_eq!(skill.source.server, "server-a");
        assert!(skill.permissions.scripts && !skill.permissions.network);
        assert_eq!(skill.resources[0].path, "scripts/run.sh");
        assert_eq!(
            skill.resources[0].digest.as_deref(),
            Some(sha256_hex(b"echo v1").as_str())
        );
        assert_eq!(
            client
                .read_resource(&skill, "scripts/run.sh")
                .await
                .unwrap(),
            b"echo v1"
        );
    }

    #[tokio::test]
    async fn legacy_text_only_skill_loads_with_local_digest_and_no_permissions() {
        let transport = FakeTransport::new();
        transport.add_skill(
            serde_json::json!({"name": "old", "description": "legacy", "version": "1"}),
            serde_json::json!({"name": "old", "version": "1", "content": "old body"}),
        );
        let client = RemoteSkillClient::new(transport, "server-old");
        let list = client.list_skills().await.unwrap();
        assert!(list[0].legacy);
        assert!(list[0].digest.is_none());

        let skill = client.get_skill("old").await.unwrap();
        assert!(skill.legacy);
        assert_eq!(skill.digest, sha256_hex(b"old body"));
        assert!(!skill.permissions.scripts && !skill.permissions.network);
        assert!(skill.resources.is_empty());
    }

    #[tokio::test]
    async fn invalid_remote_metadata_is_rejected() {
        let transport = FakeTransport::new();
        // Digest mismatch between server metadata and body.
        transport.add_skill(
            serde_json::json!({"name": "bad", "version": "1", "digest": format!("sha256:{}", "0".repeat(64))}),
            serde_json::json!({
                "name": "bad", "version": "1", "content": "content",
                "digest": format!("sha256:{}", "0".repeat(64))
            }),
        );
        // Unknown permission.
        transport.add_skill(
            serde_json::json!({"name": "perm", "version": "1"}),
            remote_skill_body(
                "perm",
                "1",
                "content",
                serde_json::json!({"permissions": {"shell": true}}),
            ),
        );
        // Resource traversal / missing digest in non-legacy skill.
        transport.add_skill(
            serde_json::json!({"name": "path", "version": "1"}),
            remote_skill_body(
                "path",
                "1",
                "content",
                serde_json::json!({"resources": [{"path": "../escape.sh"}]}),
            ),
        );
        transport.add_skill(
            serde_json::json!({"name": "nodigest", "version": "1"}),
            remote_skill_body(
                "nodigest",
                "1",
                "content",
                serde_json::json!({"resources": [{"path": "scripts/run.sh"}]}),
            ),
        );
        let client = RemoteSkillClient::new(transport, "srv");
        assert!(matches!(
            client.get_skill("bad").await,
            Err(RemoteSkillError::Payload(_))
        ));
        assert!(matches!(
            client.get_skill("perm").await,
            Err(RemoteSkillError::Payload(_))
        ));
        assert!(matches!(
            client.get_skill("path").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
        assert!(matches!(
            client.get_skill("nodigest").await,
            Err(RemoteSkillError::Payload(_))
        ));
    }

    #[tokio::test]
    async fn resource_read_checks_listing_path_size_and_digest() {
        let transport = FakeTransport::new();
        add_full_skill(&transport, "echo v1");
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("reader").await.unwrap();
        assert!(matches!(
            client.read_resource(&skill, "../etc/passwd").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
        assert!(matches!(
            client.read_resource(&skill, "scripts/other.sh").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
        // Mutating the served resource content invalidates the declared digest.
        // Reuse the same FakeTransport behind the client is not exposed, so
        // create a second client over a fresh transport with mismatched digest.
        let bad_transport = FakeTransport::new();
        let content = "# Skill\n\nUse the script.";
        let resources = serde_json::json!([{
            "path": "scripts/run.sh",
            "uri": "skill://reader/scripts/run.sh",
            "digest": sha256_hex(b"echo v1"),
            "size": 7
        }]);
        let manifest = serde_json::json!({
            "name": "reader", "version": "1", "digest": body_digest(content),
            "resources": resources
        });
        let body = remote_skill_body(
            "reader",
            "1",
            content,
            serde_json::json!({"resources": resources}),
        );
        bad_transport.add_skill(manifest, body);
        bad_transport.add_resource("skill://reader/scripts/run.sh", "tampered");
        let bad_client = RemoteSkillClient::new(bad_transport, "srv");
        let bad_skill = bad_client.get_skill("reader").await.unwrap();
        assert!(matches!(
            bad_client.read_resource(&bad_skill, "scripts/run.sh").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
    }

    #[tokio::test]
    async fn authorization_rejects_server_content_changes_after_approval() {
        let transport = FakeTransport::new();
        add_full_skill(&transport, "echo v1");
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("reader").await.unwrap();
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: true,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: true,
        };
        assert!(client.authorize_execution(&skill, &approval).await.is_ok());

        // Approve mismatched digest / bundle / missing sandbox.
        let wrong_digest = SkillExecutionApproval {
            digest: sha256_hex(b"other"),
            ..approval.clone()
        };
        assert!(matches!(
            client.authorize_execution(&skill, &wrong_digest).await,
            Err(RemoteSkillError::PermissionDenied(_))
        ));
        let no_sandbox = SkillExecutionApproval {
            sandboxed: false,
            ..approval.clone()
        };
        assert!(matches!(
            client.authorize_execution(&skill, &no_sandbox).await,
            Err(RemoteSkillError::PermissionDenied(_))
        ));
        let wrong_bundle = SkillExecutionApproval {
            bundle_digest: Some(format!("sha256:{}", "0".repeat(64))),
            ..approval
        };
        assert!(matches!(
            client.authorize_execution(&skill, &wrong_bundle).await,
            Err(RemoteSkillError::PermissionDenied(_))
        ));
    }

    #[tokio::test]
    async fn authorization_rejects_network_without_permission() {
        let transport = FakeTransport::new();
        let content = "body";
        let manifest = serde_json::json!({
            "name": "net", "version": "3", "digest": body_digest(content),
            "permissions": {"network": true, "scripts": false}
        });
        let body = remote_skill_body(
            "net",
            "3",
            content,
            serde_json::json!({"permissions": {"network": true, "scripts": false}}),
        );
        transport.add_skill(manifest, body);
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("net").await.unwrap();
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: false,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: true,
        };
        assert!(matches!(
            client.authorize_execution(&skill, &approval).await,
            Err(RemoteSkillError::PermissionDenied(_))
        ));
    }

    #[tokio::test]
    async fn authorization_rejects_content_changed_on_server_after_load() {
        struct MutatingTransport {
            inner: Arc<FakeTransport>,
        }
        #[async_trait]
        impl RemoteSkillTransport for MutatingTransport {
            async fn list_skills(&self) -> Result<Value, String> {
                self.inner.list_skills().await
            }
            async fn get_skill(&self, name: &str) -> Result<Value, String> {
                self.inner.get_skill(name).await
            }
            async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String> {
                self.inner.read_resource(uri).await
            }
        }
        let transport = Arc::new(FakeTransport::new());
        add_full_skill(&transport, "echo v1");
        let client = RemoteSkillClient::new(
            MutatingTransport {
                inner: transport.clone(),
            },
            "srv",
        );
        let skill = client.get_skill("reader").await.unwrap();
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: true,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: true,
        };
        // Server changes content after load/approval.
        let new_content = "# Skill\n\nChanged server body.";
        transport.add_skill(
            serde_json::json!({"name": "reader", "version": "2", "digest": body_digest(new_content)}),
            remote_skill_body("reader", "2", new_content, serde_json::json!({})),
        );
        assert!(matches!(
            client.authorize_execution(&skill, &approval).await,
            Err(RemoteSkillError::PermissionDenied(_))
        ));
    }

    struct FakeEnv {
        caps: EnvironmentCapabilities,
    }

    #[async_trait]
    impl ExecutionEnvironment for FakeEnv {
        fn kind(&self) -> &str {
            "fake"
        }
        fn capabilities(&self) -> EnvironmentCapabilities {
            self.caps
        }
        async fn prepare(
            &self,
            _spec: &crate::execution_env::EnvironmentSpec,
        ) -> Result<EnvironmentHandle, crate::execution_env::EnvironmentError> {
            Err(crate::execution_env::EnvironmentError::Remote(
                "not used".to_string(),
            ))
        }
        async fn execute(
            &self,
            _handle: &EnvironmentHandle,
            command: &EnvironmentCommand,
        ) -> Result<CommandOutput, crate::execution_env::EnvironmentError> {
            Ok(CommandOutput {
                stdout: format!("ran {} {:?}", command.program, command.args),
                stderr: String::new(),
                exit_code: 0,
                elapsed_ms: 1,
            })
        }
        async fn status(
            &self,
            _handle: &EnvironmentHandle,
        ) -> Result<crate::execution_env::EnvironmentStatus, crate::execution_env::EnvironmentError>
        {
            Ok(crate::execution_env::EnvironmentStatus {
                state: EnvironmentState::Ready,
                workspace_version: None,
                tool_state_version: None,
                detail: None,
            })
        }
        async fn reconnect(
            &self,
            handle: &EnvironmentHandle,
        ) -> Result<crate::execution_env::EnvironmentStatus, crate::execution_env::EnvironmentError>
        {
            self.status(handle).await
        }
        async fn release(
            &self,
            _handle: &EnvironmentHandle,
        ) -> Result<(), crate::execution_env::EnvironmentError> {
            Ok(())
        }
        async fn manifest(
            &self,
            _handle: &EnvironmentHandle,
        ) -> Result<WorkspaceManifest, crate::execution_env::EnvironmentError> {
            Ok(WorkspaceManifest {
                workspace_version: "w".to_string(),
                files: BTreeMap::new(),
                tool_state_version: None,
            })
        }
    }

    fn handle(caps: EnvironmentCapabilities) -> EnvironmentHandle {
        EnvironmentHandle {
            env_id: "env-1".to_string(),
            kind: "fake".to_string(),
            workspace_path: None,
            capabilities: caps,
        }
    }

    #[tokio::test]
    async fn script_execution_requires_isolated_capable_environment() {
        let transport = FakeTransport::new();
        add_full_skill(&transport, "echo v1");
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("reader").await.unwrap();
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: true,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: true,
        };
        let command = EnvironmentCommand::new("bash").arg("scripts/run.sh");

        // Local subprocess does not declare isolation/resource limits.
        let weak = FakeEnv {
            caps: EnvironmentCapabilities {
                file_isolation: false,
                network_control: false,
                resource_limits: false,
                snapshots: true,
            },
        };
        assert!(matches!(
            client
                .run_script(&weak, &handle(weak.caps), &skill, &approval, &command)
                .await,
            Err(RemoteSkillError::Environment(_))
        ));

        let strong_caps = EnvironmentCapabilities {
            file_isolation: true,
            network_control: false,
            resource_limits: true,
            snapshots: false,
        };
        let strong = FakeEnv { caps: strong_caps };
        let output = client
            .run_script(&strong, &handle(strong_caps), &skill, &approval, &command)
            .await
            .unwrap();
        assert_eq!(
            output.stdout,
            r#"ran /bin/bash ["--noprofile", "--norc", "-p", "-c", "--", "echo v1"]"#
        );

        // Claiming sandboxed on a weak environment cannot bypass capability checks.
        let weak_handle = handle(weak.caps);
        assert!(verify_script_environment(&skill, weak_handle.capabilities).is_err());
    }

    #[tokio::test]
    async fn script_execution_rejects_unbound_commands_and_changed_script_bytes() {
        let transport = FakeTransport::new();
        add_full_skill(&transport, "echo v1");
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("reader").await.unwrap();
        let mut approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: true,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: true,
        };
        let env = FakeEnv {
            caps: EnvironmentCapabilities {
                file_isolation: true,
                network_control: true,
                resource_limits: true,
                snapshots: false,
            },
        };
        let handle = handle(env.caps);
        let valid = EnvironmentCommand::new("bash").arg("scripts/run.sh");
        for command in [
            EnvironmentCommand::new("python").arg("scripts/run.sh"),
            EnvironmentCommand::new("bash")
                .arg("-c")
                .arg("echo changed"),
            EnvironmentCommand::new("bash").arg("scripts/other.sh"),
            valid.clone().arg("extra"),
        ] {
            assert!(client
                .run_script(&env, &handle, &skill, &approval, &command)
                .await
                .is_err());
        }
        client
            .transport
            .add_resource("skill://reader/scripts/run.sh", "echo v2");
        assert!(matches!(
            client
                .run_script(&env, &handle, &skill, &approval, &valid)
                .await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
        approval.bundle_digest = None;
        assert!(matches!(
            client
                .run_script(&env, &handle, &skill, &approval, &valid)
                .await,
            Err(RemoteSkillError::PermissionDenied(_))
        ));
    }

    #[tokio::test]
    async fn binary_blob_resource_is_rejected() {
        let transport = FakeTransport::new();
        let content = "body";
        let resources = serde_json::json!([{
            "path": "blob.bin",
            "uri": "skill://b/blob.bin",
            "digest": sha256_hex(b"binary")
        }]);
        transport.add_skill(
            serde_json::json!({
                "name": "b", "version": "1", "digest": body_digest(content), "resources": resources
            }),
            remote_skill_body(
                "b",
                "1",
                content,
                serde_json::json!({"resources": resources}),
            ),
        );
        transport.resources.lock().unwrap().insert(
            "skill://b/blob.bin".to_string(),
            RemoteResourcePayload {
                uri: "skill://b/blob.bin".to_string(),
                text: None,
                blob_base64: Some("AA==".to_string()),
                media_type: Some("application/octet-stream".to_string()),
            },
        );
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("b").await.unwrap();
        assert!(matches!(
            client.read_resource(&skill, "blob.bin").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
    }

    #[tokio::test]
    async fn permissions_change_after_load_blocks_authorization_and_weak_run_script() {
        struct MutTransport {
            inner: Arc<FakeTransport>,
        }
        #[async_trait]
        impl RemoteSkillTransport for MutTransport {
            async fn list_skills(&self) -> Result<Value, String> {
                self.inner.list_skills().await
            }
            async fn get_skill(&self, name: &str) -> Result<Value, String> {
                self.inner.get_skill(name).await
            }
            async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String> {
                self.inner.read_resource(uri).await
            }
        }
        let transport = Arc::new(FakeTransport::new());
        let content = "body";
        let manifest = serde_json::json!({
            "name": "p", "version": "1", "digest": body_digest(content),
            "permissions": {"network": false, "scripts": false}
        });
        let body = remote_skill_body(
            "p",
            "1",
            content,
            serde_json::json!({"permissions": {"network": false, "scripts": false}}),
        );
        transport.add_skill(manifest, body);
        let client = RemoteSkillClient::new(
            MutTransport {
                inner: transport.clone(),
            },
            "srv",
        );
        let skill = client.get_skill("p").await.unwrap();
        assert!(!skill.permissions.scripts);
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: true,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: true,
        };
        // Server silently grants scripts without changing the body digest or
        // version; the bundle digest (permissions included) must catch it.
        let elevated_manifest = serde_json::json!({
            "name": "p", "version": "1", "digest": body_digest(content),
            "permissions": {"network": false, "scripts": true}
        });
        let elevated_body = remote_skill_body(
            "p",
            "1",
            content,
            serde_json::json!({"permissions": {"network": false, "scripts": true}}),
        );
        transport.add_skill(elevated_manifest, elevated_body);
        assert!(matches!(
            client.authorize_execution(&skill, &approval).await,
            Err(RemoteSkillError::PermissionDenied(_))
        ));
        let weak = FakeEnv {
            caps: EnvironmentCapabilities {
                file_isolation: false,
                network_control: false,
                resource_limits: false,
                snapshots: true,
            },
        };
        assert!(matches!(
            client
                .run_script(
                    &weak,
                    &handle(weak.caps),
                    &skill,
                    &approval,
                    &EnvironmentCommand::new("bash"),
                )
                .await,
            Err(RemoteSkillError::PermissionDenied(_)) | Err(RemoteSkillError::Environment(_))
        ));
    }

    #[tokio::test]
    async fn resource_size_uri_and_legacy_content_changes_are_rejected() {
        // Declared size mismatch.
        let transport = FakeTransport::new();
        let content = "body";
        let resources = serde_json::json!([{
            "path": "a.txt", "uri": "skill://a/a.txt",
            "digest": sha256_hex(b"hello"), "size": 99
        }]);
        transport.add_skill(
            serde_json::json!({"name": "a", "version": "1", "digest": body_digest(content), "resources": resources}),
            remote_skill_body("a", "1", content, serde_json::json!({"resources": resources})),
        );
        transport.add_resource("skill://a/a.txt", "hello");
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("a").await.unwrap();
        assert!(matches!(
            client.read_resource(&skill, "a.txt").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));

        // Payload URI mismatch.
        let transport = FakeTransport::new();
        let resources = serde_json::json!([{
            "path": "b.txt", "uri": "skill://b/b.txt",
            "digest": sha256_hex(b"hello"), "size": 5
        }]);
        transport.add_skill(
            serde_json::json!({"name": "b", "version": "1", "digest": body_digest(content), "resources": resources}),
            remote_skill_body("b", "1", content, serde_json::json!({"resources": resources})),
        );
        transport.resources.lock().unwrap().insert(
            "skill://b/b.txt".to_string(),
            RemoteResourcePayload {
                uri: "skill://wrong/b.txt".to_string(),
                text: Some("hello".to_string()),
                blob_base64: None,
                media_type: None,
            },
        );
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("b").await.unwrap();
        assert!(matches!(
            client.read_resource(&skill, "b.txt").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));

        // Legacy resource without digest is pinned on first read.
        let transport = FakeTransport::new();
        let legacy_manifest = serde_json::json!({
            "name": "old", "version": "1",
            "resources": [{"path": "legacy.txt", "uri": "skill://old/legacy.txt"}]
        });
        let legacy_body = serde_json::json!({
            "name": "old", "version": "1", "content": "legacy body",
            "resources": [{"path": "legacy.txt", "uri": "skill://old/legacy.txt"}]
        });
        transport.add_skill(legacy_manifest, legacy_body);
        transport.add_resource("skill://old/legacy.txt", "v1");
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("old").await.unwrap();
        assert_eq!(
            client.read_resource(&skill, "legacy.txt").await.unwrap(),
            b"v1"
        );
        // Re-open the same transport and mutate content; with the client kept
        // alive the pinned digest must reject the change.
        let pinned = client.read_resource(&skill, "legacy.txt").await;
        assert_eq!(pinned.unwrap(), b"v1");
        // Use a transport we can mutate after first read.
        struct SharedTransport(Arc<FakeTransport>);
        #[async_trait]
        impl RemoteSkillTransport for SharedTransport {
            async fn list_skills(&self) -> Result<Value, String> {
                self.0.list_skills().await
            }
            async fn get_skill(&self, name: &str) -> Result<Value, String> {
                self.0.get_skill(name).await
            }
            async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String> {
                self.0.read_resource(uri).await
            }
        }
        let shared = Arc::new(FakeTransport::new());
        shared.add_skill(
            serde_json::json!({
                "name": "old2", "version": "1",
                "resources": [{"path": "legacy.txt", "uri": "skill://old2/legacy.txt"}]
            }),
            serde_json::json!({
                "name": "old2", "version": "1", "content": "legacy body",
                "resources": [{"path": "legacy.txt", "uri": "skill://old2/legacy.txt"}]
            }),
        );
        shared.add_resource("skill://old2/legacy.txt", "v1");
        let client = RemoteSkillClient::new(SharedTransport(shared.clone()), "srv");
        let skill = client.get_skill("old2").await.unwrap();
        assert_eq!(
            client.read_resource(&skill, "legacy.txt").await.unwrap(),
            b"v1"
        );
        shared.add_resource("skill://old2/legacy.txt", "tampered");
        assert!(matches!(
            client.read_resource(&skill, "legacy.txt").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
    }

    #[tokio::test]
    async fn manifest_entry_limit_is_enforced() {
        let transport = FakeTransport::new();
        for index in 0..=MAX_REMOTE_SKILL_MANIFEST_ENTRIES {
            let name = format!("skill-{index}");
            transport.add_skill(
                serde_json::json!({"name": name, "version": "1"}),
                serde_json::json!({"name": name, "version": "1", "content": "body"}),
            );
        }
        let client = RemoteSkillClient::new(transport, "srv");
        assert!(matches!(
            client.list_skills().await,
            Err(RemoteSkillError::TooLarge(_))
        ));
    }

    #[tokio::test]
    async fn text_only_remote_skill_cannot_run_scripts_even_in_strong_environment() {
        let transport = FakeTransport::new();
        let content = "text skill";
        let permissions = serde_json::json!({"network": false, "scripts": false});
        transport.add_skill(
            serde_json::json!({
                "name": "plain",
                "version": "1",
                "digest": body_digest(content),
                "permissions": permissions,
            }),
            remote_skill_body(
                "plain",
                "1",
                content,
                serde_json::json!({"permissions": permissions}),
            ),
        );
        let client = RemoteSkillClient::new(transport, "srv");
        let skill = client.get_skill("plain").await.unwrap();
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: true,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: true,
        };
        let caps = EnvironmentCapabilities {
            file_isolation: true,
            network_control: true,
            resource_limits: true,
            snapshots: true,
        };
        let env = FakeEnv { caps };
        let error = client
            .run_script(
                &env,
                &handle(caps),
                &skill,
                &approval,
                &EnvironmentCommand::new("sh").arg("-c").arg("echo nope"),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteSkillError::PermissionDenied(_)));
        assert!(verify_script_environment(&skill, caps).is_err());
    }

    #[tokio::test]
    async fn legacy_resource_digest_survives_client_rebuild() {
        struct SharedTransport(Arc<FakeTransport>);
        #[async_trait]
        impl RemoteSkillTransport for SharedTransport {
            async fn list_skills(&self) -> Result<Value, String> {
                self.0.list_skills().await
            }
            async fn get_skill(&self, name: &str) -> Result<Value, String> {
                self.0.get_skill(name).await
            }
            async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String> {
                self.0.read_resource(uri).await
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let store_path = dir.path().join("legacy-digests.json");
        let shared = Arc::new(FakeTransport::new());
        shared.add_skill(
            serde_json::json!({
                "name": "old3", "version": "1",
                "resources": [{"path": "legacy.txt", "uri": "skill://old3/legacy.txt"}]
            }),
            serde_json::json!({
                "name": "old3", "version": "1", "content": "legacy body",
                "resources": [{"path": "legacy.txt", "uri": "skill://old3/legacy.txt"}]
            }),
        );
        shared.add_resource("skill://old3/legacy.txt", "v1");
        let first = RemoteSkillClient::new(SharedTransport(shared.clone()), "srv")
            .with_legacy_digest_persistence(&store_path)
            .unwrap();
        let skill = first.get_skill("old3").await.unwrap();
        assert_eq!(
            first.read_resource(&skill, "legacy.txt").await.unwrap(),
            b"v1"
        );
        assert!(store_path.exists());

        // A rebuilt client with the same persisted store rejects tampering.
        shared.add_resource("skill://old3/legacy.txt", "tampered");
        let rebuilt = RemoteSkillClient::new(SharedTransport(shared.clone()), "srv")
            .with_legacy_digest_persistence(&store_path)
            .unwrap();
        let skill = rebuilt.get_skill("old3").await.unwrap();
        assert!(matches!(
            rebuilt.read_resource(&skill, "legacy.txt").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
        // Authorization also verifies already-pinned legacy resources before
        // granting execution rights.
        let approval = SkillExecutionApproval {
            digest: skill.digest.clone(),
            scripts_allowed: false,
            network_allowed: false,
            bundle_digest: Some(skill.bundle_digest.clone()),
            sandboxed: false,
        };
        assert!(matches!(
            rebuilt.authorize_execution(&skill, &approval).await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
    }

    #[tokio::test]
    async fn resource_uri_must_stay_in_skill_namespace() {
        let transport = FakeTransport::new();
        let content = "body";
        let resources = serde_json::json!([{
            "path": "a.txt",
            "uri": "skill://other/a.txt",
            "digest": sha256_hex(b"hello"),
            "size": 5
        }]);
        transport.add_skill(
            serde_json::json!({
                "name": "ns", "version": "1", "digest": body_digest(content), "resources": resources
            }),
            remote_skill_body(
                "ns",
                "1",
                content,
                serde_json::json!({"resources": resources}),
            ),
        );
        let client = RemoteSkillClient::new(transport, "srv");
        assert!(matches!(
            client.get_skill("ns").await,
            Err(RemoteSkillError::ResourceRejected(_))
        ));
    }

    #[tokio::test]
    async fn oversized_value_tree_is_rejected_before_deserialization() {
        let transport = FakeTransport::new();
        transport.add_skill(
            serde_json::json!({
                "name": "huge",
                "description": "x".repeat(MAX_REMOTE_SKILL_RESPONSE_BYTES + 1),
                "version": "1"
            }),
            serde_json::json!({"name": "huge", "version": "1", "content": "body"}),
        );
        let client = RemoteSkillClient::new(transport, "srv");
        assert!(matches!(
            client.list_skills().await,
            Err(RemoteSkillError::TooLarge(_))
        ));
    }

    #[tokio::test]
    async fn remote_skill_names_and_uris_reject_traversal() {
        let transport = FakeTransport::new();
        transport.add_skill(
            serde_json::json!({"name": "../evil", "version": "1"}),
            serde_json::json!({"name": "../evil", "version": "1", "content": "body"}),
        );
        let client = RemoteSkillClient::new(transport, "srv");
        assert!(client.list_skills().await.is_err());
        assert!(client.get_skill("../evil").await.is_err());

        for bad_name in ["a/b", "a\\b", "a:b", "a b", "a..b", ""] {
            let transport = FakeTransport::new();
            transport.add_skill(
                serde_json::json!({"name": bad_name, "version": "1"}),
                serde_json::json!({"name": bad_name, "version": "1", "content": "body"}),
            );
            let client = RemoteSkillClient::new(transport, "srv");
            assert!(
                client.get_skill(bad_name).await.is_err(),
                "name {bad_name:?}"
            );
        }

        for bad_uri in [
            "skill://reader/../other/a.txt",
            "skill://reader/a.txt/../x",
            "skill://reader/./a.txt",
            "skill://reader/other.txt",
        ] {
            let transport = FakeTransport::new();
            transport.add_skill(
                serde_json::json!({
                    "name": "reader", "version": "1",
                    "resources": [{"path": "a.txt", "uri": bad_uri}]
                }),
                serde_json::json!({
                    "name": "reader", "version": "1", "content": "body",
                    "resources": [{"path": "a.txt", "uri": bad_uri}]
                }),
            );
            let client = RemoteSkillClient::new(transport, "srv");
            assert!(
                matches!(
                    client.get_skill("reader").await,
                    Err(RemoteSkillError::ResourceRejected(_))
                ),
                "URI {bad_uri:?} must be rejected"
            );
        }
    }

    #[test]
    fn remote_skill_paths_reject_cross_platform_traversal_and_drive_paths() {
        for bad in [
            "../escape.txt",
            "..\\escape.txt",
            "a/../b.txt",
            "a\\..\\b.txt",
            "/etc/passwd",
            "\\etc\\passwd",
            "C:\\Windows\\system32\\x.dll",
            "C:foo.txt",
            "\\\\server\\share\\secret.txt",
            "a//b.txt",
            "a\\\\b.txt",
            "./a.txt",
            "a/./b.txt",
            "assets/a\0.txt",
            "   ",
        ] {
            assert!(
                safe_remote_path(bad).is_err(),
                "path {bad:?} must be rejected"
            );
        }
        assert_eq!(
            safe_remote_path("assets/data.txt").unwrap(),
            "assets/data.txt"
        );
        assert_eq!(
            safe_remote_path("assets\\data.txt").unwrap(),
            "assets/data.txt"
        );
        for bad_name in [
            "a/b", "a\\b", "a:b", "..", "../evil", "a..b", "a b", "C:name", "a\0b",
        ] {
            assert!(
                !safe_skill_name(bad_name),
                "name {bad_name:?} must be rejected"
            );
        }
        assert!(safe_skill_name("reader-1_ok"));
        assert!(!safe_skill_name(""));
    }

    #[tokio::test]
    async fn concurrent_legacy_digest_pins_are_merged_under_file_lock() {
        struct SharedTransport(Arc<FakeTransport>);
        #[async_trait]
        impl RemoteSkillTransport for SharedTransport {
            async fn list_skills(&self) -> Result<Value, String> {
                self.0.list_skills().await
            }
            async fn get_skill(&self, name: &str) -> Result<Value, String> {
                self.0.get_skill(name).await
            }
            async fn read_resource(&self, uri: &str) -> Result<RemoteResourcePayload, String> {
                self.0.read_resource(uri).await
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let store_path = dir.path().join("legacy-digests.json");
        let shared = Arc::new(FakeTransport::new());
        for name in ["oldA", "oldB"] {
            let uri = format!("skill://{name}/r.txt");
            shared.add_skill(
                serde_json::json!({
                    "name": name, "version": "1",
                    "resources": [{"path": "r.txt", "uri": uri}]
                }),
                serde_json::json!({
                    "name": name, "version": "1", "content": "body",
                    "resources": [{"path": "r.txt", "uri": uri}]
                }),
            );
            shared.add_resource(&uri, "content");
        }
        let a = RemoteSkillClient::new(SharedTransport(shared.clone()), "srv")
            .with_legacy_digest_persistence(&store_path)
            .unwrap();
        let b = RemoteSkillClient::new(SharedTransport(shared.clone()), "srv")
            .with_legacy_digest_persistence(&store_path)
            .unwrap();
        let skill_a = a.get_skill("oldA").await.unwrap();
        let skill_b = b.get_skill("oldB").await.unwrap();
        let (ra, rb) = tokio::join!(
            a.read_resource(&skill_a, "r.txt"),
            b.read_resource(&skill_b, "r.txt"),
        );
        ra.unwrap();
        rb.unwrap();
        let stored: BTreeMap<String, String> =
            serde_json::from_slice(&std::fs::read(&store_path).unwrap()).unwrap();
        assert!(stored.contains_key("srv|oldA|r.txt"));
        assert!(stored.contains_key("srv|oldB|r.txt"));
        assert_eq!(stored.len(), 2);
    }
}
