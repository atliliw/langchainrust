//! Versioned, owner-scoped storage for exported workspace artifacts.
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use lc_core::identity::Principal;
use serde::{Deserialize, Serialize};

use super::docker::{DockerExecutionEnvironment, WorkspaceArtifact};
use super::{now_ns, sha256_hex, EnvironmentError, EnvironmentHandle, MAX_MANIFEST_FILE_BYTES};

const HEADER_LIMIT: usize = 16 * 1024;

/// A registered, immutable artifact version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedWorkspaceArtifact {
    /// Stable version identifier.
    pub id: String,
    /// Owning tenant and subject.
    pub owner: Principal,
    /// Run the host associated with this artifact.
    pub run_id: String,
    /// Version-bound provenance from the workspace.
    pub workspace: WorkspaceArtifact,
}

/// Local artifact export store. Use a dedicated directory protected from
/// untrusted writers. Hosts must authorize the supplying workspace/run
/// association before calling export, and supply the requester from trusted
/// authentication when reading.
#[derive(Debug, Clone)]
pub struct WorkspaceArtifactStore {
    root: PathBuf,
}

impl WorkspaceArtifactStore {
    /// Opens a host-owned store directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, EnvironmentError> {
        std::fs::create_dir_all(root.as_ref()).map_err(io)?;
        Ok(Self {
            root: root.as_ref().canonicalize().map_err(io)?,
        })
    }

    /// Copies verified bytes into an immutable version scoped to this owner and run.
    pub async fn export(
        &self,
        owner: &Principal,
        run_id: &str,
        environment: &DockerExecutionEnvironment,
        handle: &EnvironmentHandle,
        artifact: &WorkspaceArtifact,
    ) -> Result<SavedWorkspaceArtifact, EnvironmentError> {
        let bytes = environment.read_artifact(handle, artifact).await?;
        self.publish_verified(owner, run_id, artifact, &bytes)
    }

    /// Publishes bytes from another trusted workspace adapter. The host must
    /// authorize the run and attest the provenance. The store verifies that
    /// the bytes match the supplied digest and commits an immutable version.
    pub fn publish_verified(
        &self,
        owner: &Principal,
        run_id: &str,
        workspace: &WorkspaceArtifact,
        bytes: &[u8],
    ) -> Result<SavedWorkspaceArtifact, EnvironmentError> {
        let location = self.scope(owner, run_id)?;
        if bytes.len() as u64 > MAX_MANIFEST_FILE_BYTES || sha256_hex(bytes) != workspace.digest {
            return Err(EnvironmentError::Conflict(
                "exported bytes did not match the artifact".into(),
            ));
        }
        let id = artifact_id(owner, run_id, workspace)?;
        let saved = SavedWorkspaceArtifact {
            id: id.clone(),
            owner: owner.clone(),
            run_id: run_id.into(),
            workspace: workspace.clone(),
        };
        let header = serde_json::to_vec(&saved).map_err(store)?;
        if header.len() >= HEADER_LIMIT {
            return Err(EnvironmentError::PayloadTooLarge(
                "artifact provenance exceeds the header limit".into(),
            ));
        }
        std::fs::create_dir_all(&location).map_err(io)?;
        let target = location.join(&id);
        let staging = location.join(format!(".{}-{}", std::process::id(), now_ns()));
        // Using a private staging file allows readers to see only complete
        // versions. Linking is atomic and never replaces an existing version.
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)
            .map_err(io)?;
        let result = (|| {
            file.write_all(&header).map_err(io)?;
            file.write_all(b"\n").map_err(io)?;
            file.write_all(bytes).map_err(io)?;
            file.sync_all().map_err(io)?;
            drop(file);
            match std::fs::hard_link(&staging, &target) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    let (existing, previous) = self.read(owner, run_id, &id)?;
                    if existing == saved && previous == bytes {
                        Ok(())
                    } else {
                        Err(EnvironmentError::Conflict(
                            "artifact version already exists".into(),
                        ))
                    }
                }
                Err(error) => Err(io(error)),
            }
        })();
        let _ = std::fs::remove_file(staging);
        result.map(|()| saved)
    }

    /// Reads a committed version for this owner and run, verifying provenance
    /// and content on every read. Other owners see a missing version.
    pub fn read(
        &self,
        principal: &Principal,
        run_id: &str,
        id: &str,
    ) -> Result<(SavedWorkspaceArtifact, Vec<u8>), EnvironmentError> {
        if id.len() != 64 || !id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(EnvironmentError::Io("invalid artifact identifier".into()));
        }
        let path = self.scope(principal, run_id)?.join(id);
        let file = File::open(path).map_err(|_| EnvironmentError::SessionNotFound(id.into()))?;
        let mut input = BufReader::new(file);
        let mut header = String::new();
        if input
            .by_ref()
            .take(HEADER_LIMIT as u64)
            .read_line(&mut header)
            .map_err(io)?
            == 0
            || !header.ends_with('\n')
        {
            return Err(EnvironmentError::StateMismatch(
                "invalid artifact record".into(),
            ));
        }
        let item: SavedWorkspaceArtifact = serde_json::from_str(&header).map_err(store)?;
        let expected = artifact_id(principal, run_id, &item.workspace)?;
        if item.owner != *principal || item.run_id != run_id || item.id != id || expected != id {
            return Err(EnvironmentError::SessionNotFound(id.into()));
        }
        let mut bytes = Vec::new();
        input
            .take(MAX_MANIFEST_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(io)?;
        if bytes.len() as u64 > MAX_MANIFEST_FILE_BYTES
            || sha256_hex(&bytes) != item.workspace.digest
        {
            return Err(EnvironmentError::StateMismatch(
                "saved artifact integrity check failed".into(),
            ));
        }
        Ok((item, bytes))
    }

    fn scope(&self, owner: &Principal, run_id: &str) -> Result<PathBuf, EnvironmentError> {
        for value in [&owner.tenant_id, &owner.subject, run_id] {
            if value.trim().is_empty() || value.len() > 512 || value.chars().any(char::is_control) {
                return Err(EnvironmentError::Io(
                    "invalid artifact ownership or run scope".into(),
                ));
            }
        }
        let scope = serde_json::to_vec(&(owner, run_id)).map_err(store)?;
        Ok(self.root.join(sha256_hex(&scope)))
    }
}

fn artifact_id(
    owner: &Principal,
    run_id: &str,
    artifact: &WorkspaceArtifact,
) -> Result<String, EnvironmentError> {
    let key = serde_json::to_vec(&(owner, run_id, artifact)).map_err(store)?;
    Ok(sha256_hex(&key))
}

fn io(error: std::io::Error) -> EnvironmentError {
    EnvironmentError::Io(error.to_string())
}

fn store(error: serde_json::Error) -> EnvironmentError {
    EnvironmentError::Store(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_versions_are_idempotent_immutable_and_scoped() {
        let root = tempfile::tempdir().unwrap();
        let store = WorkspaceArtifactStore::new(root.path()).unwrap();
        let owner = Principal::new("tenant", "owner");
        let other = Principal::new("tenant", "other");
        let workspace = WorkspaceArtifact {
            environment_id: "test-workspace".into(),
            path: "file.txt".into(),
            workspace_version: "first".into(),
            digest: sha256_hex(b"data"),
        };
        let first = store
            .publish_verified(&owner, "run", &workspace, b"data")
            .unwrap();
        assert_eq!(
            store
                .publish_verified(&owner, "run", &workspace, b"data")
                .unwrap(),
            first
        );
        assert!(store.read(&other, "run", &first.id).is_err());
        assert!(store.read(&owner, "other-run", &first.id).is_err());
        let new = WorkspaceArtifact {
            digest: sha256_hex(b"new"),
            workspace_version: "second".into(),
            ..workspace
        };
        let second = store.publish_verified(&owner, "run", &new, b"new").unwrap();
        assert_ne!(first.id, second.id);
        assert!(store
            .publish_verified(&owner, "run", &new, b"data")
            .is_err());
        let reopened = WorkspaceArtifactStore::new(root.path()).unwrap();
        assert_eq!(reopened.read(&owner, "run", &first.id).unwrap().1, b"data");
        assert_eq!(reopened.read(&owner, "run", &second.id).unwrap().1, b"new");
        std::fs::write(
            store.scope(&owner, "run").unwrap().join(first.id.as_str()),
            "corrupt",
        )
        .unwrap();
        assert!(reopened.read(&owner, "run", &first.id).is_err());
    }
}
