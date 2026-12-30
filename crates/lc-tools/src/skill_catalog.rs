//! Scoped discovery and on-demand loading of local and MCP skills.
use crate::remote_skills::{
    RemoteSkill, RemoteSkillClient, RemoteSkillError, RemoteSkillManifest, RemoteSkillTransport,
};
use crate::skills::{preview_skill, Skill, SkillError};
use lc_core::identity::Principal;
use std::path::{Path, PathBuf};

const MAX_LOCAL_CANDIDATES: usize = 256;

/// Discoverable source for one configured skill catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkillSource {
    /// A directory registered by the host.
    Local,
    /// The configured MCP skill server.
    Mcp,
}

/// Opaque selection token bound to the authenticated catalog owner.
#[derive(Clone, Debug)]
pub struct SkillSelection {
    owner: Principal,
    name: String,
    description: String,
    source: SkillSource,
    token: SelectionToken,
}

#[derive(Clone, Debug)]
enum SelectionToken {
    Local {
        directory: PathBuf,
        digest: String,
    },
    Mcp {
        scope: String,
        manifest: Box<RemoteSkillManifest>,
    },
}

impl SkillSelection {
    /// Advertised name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Advertised summary.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Source used to disambiguate matching names.
    pub fn source(&self) -> SkillSource {
        self.source
    }
}

/// Readable instructions and metadata for a selected skill. Script dispatch
/// still requires authorization through the configured execution environment.
#[derive(Debug)]
pub enum SelectedSkill {
    /// Verified local skill.
    Local(Skill),
    /// Verified MCP skill.
    Mcp(RemoteSkill),
}

/// Failure to select a skill or validate the selection.
#[derive(Debug, thiserror::Error)]
pub enum SkillCatalogError {
    /// Catalog does not belong to the current principal or selection is stale.
    #[error("skill selection is unavailable to this principal or has changed")]
    Unauthorized,
    /// Configured local skill source failed.
    #[error(transparent)]
    Local(#[from] SkillError),
    /// Configured MCP skill source failed.
    #[error(transparent)]
    Mcp(#[from] RemoteSkillError),
    /// Host directory I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Discovery configuration for one authenticated principal.
///
/// Construct it only after authentication, with a local root and MCP client
/// already authorized for that owner. A disabled source is represented by None.
/// The catalog never caches skill bodies between selections.
pub struct SkillCatalog<'a, T: RemoteSkillTransport> {
    owner: Principal,
    local_root: Option<PathBuf>,
    remote: Option<&'a RemoteSkillClient<T>>,
}

impl<'a, T: RemoteSkillTransport> SkillCatalog<'a, T> {
    /// Configures a catalog. Local roots are resolved once and must be directories.
    pub fn new(
        owner: Principal,
        local_root: Option<&Path>,
        remote: Option<&'a RemoteSkillClient<T>>,
    ) -> Result<Self, SkillCatalogError> {
        if owner.subject.trim().is_empty() || owner.tenant_id.trim().is_empty() {
            return Err(SkillCatalogError::Unauthorized);
        }
        let local_root = local_root.map(std::fs::canonicalize).transpose()?;
        if local_root.as_ref().is_some_and(|path| !path.is_dir()) {
            return Err(SkillCatalogError::Unauthorized);
        }
        Ok(Self {
            owner,
            local_root,
            remote,
        })
    }

    /// Lists descriptions and opaque selection tokens. Local resources and
    /// remote skill bodies are loaded only after selection.
    pub async fn discover(
        &self,
        principal: &Principal,
    ) -> Result<Vec<SkillSelection>, SkillCatalogError> {
        if principal != &self.owner {
            return Err(SkillCatalogError::Unauthorized);
        }
        let mut result = Vec::new();
        if let Some(root) = &self.local_root {
            for entry in std::fs::read_dir(root)? {
                let entry = entry?;
                if entry.file_type()?.is_dir() && entry.path().join("SKILL.md").is_file() {
                    if result.len() == MAX_LOCAL_CANDIDATES {
                        return Err(SkillError::ResourcePath(
                            "too many local skill bundles".into(),
                        )
                        .into());
                    }
                    let (name, description, digest) = preview_skill(&entry.path())?;
                    result.push(SkillSelection {
                        owner: self.owner.clone(),
                        name,
                        description,
                        source: SkillSource::Local,
                        token: SelectionToken::Local {
                            directory: entry.path(),
                            digest,
                        },
                    });
                }
            }
        }
        if let Some(remote) = self.remote {
            for manifest in remote.list_skills().await? {
                if !manifest.legacy && manifest.digest.is_some() {
                    result.push(SkillSelection {
                        owner: self.owner.clone(),
                        name: manifest.name.clone(),
                        description: manifest.description.clone(),
                        source: SkillSource::Mcp,
                        token: SelectionToken::Mcp {
                            scope: remote.catalog_scope(),
                            manifest: Box::new(manifest),
                        },
                    });
                }
            }
        }
        result.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| source_name(a.source).cmp(source_name(b.source)))
        });
        Ok(result)
    }

    /// Loads a selection only for the original owner and authorized source.
    pub async fn load(
        &self,
        principal: &Principal,
        selection: &SkillSelection,
    ) -> Result<SelectedSkill, SkillCatalogError> {
        if principal != &self.owner || selection.owner != self.owner {
            return Err(SkillCatalogError::Unauthorized);
        }
        match &selection.token {
            SelectionToken::Local { directory, digest } => {
                let resolved = directory.canonicalize()?;
                if &resolved != directory || resolved.parent() != self.local_root.as_deref() {
                    return Err(SkillCatalogError::Unauthorized);
                }
                let skill = Skill::load(&resolved)?;
                if skill.content_digest() != digest || skill.name() != selection.name {
                    return Err(SkillCatalogError::Unauthorized);
                }
                Ok(SelectedSkill::Local(skill))
            }
            SelectionToken::Mcp { scope, manifest } => {
                let remote = self
                    .remote
                    .filter(|remote| remote.catalog_scope() == *scope)
                    .ok_or(SkillCatalogError::Unauthorized)?;
                Ok(SelectedSkill::Mcp(
                    remote.get_disclosed_skill(manifest).await?,
                ))
            }
        }
    }
}

fn source_name(source: SkillSource) -> &'static str {
    match source {
        SkillSource::Local => "local",
        SkillSource::Mcp => "mcp",
    }
}
