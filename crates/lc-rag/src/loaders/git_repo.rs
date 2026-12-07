//! Git repository loader (B3).
//!
//! Walks a checked-out repository and emits one [`Document`] per text file.
//! `.git`, dependency/build directories (`target`, `node_modules`, `vendor`,
//! `dist`, `build`) and hidden directories are skipped. No `git` binary or
//! network access is required — the working tree is read directly.
//!
//! The default extension allowlist covers common source and documentation
//! formats; use [`GitRepoLoader::with_extensions`] to change it.

use std::path::{Path, PathBuf};

use async_trait::async_trait;

use super::{DocumentLoader, LoaderError};
use lc_vector_stores::Document;

const SKIP_DIRS: [&str; 7] = [
    ".git",
    "target",
    "node_modules",
    "vendor",
    "dist",
    "build",
    ".idea",
];
const DEFAULT_EXTENSIONS: [&str; 16] = [
    "md", "txt", "rst", "rs", "toml", "json", "yaml", "yml", "py", "js", "ts", "go", "java", "c",
    "h", "cpp",
];

/// Git working-tree loader.
pub struct GitRepoLoader {
    root: PathBuf,
    extensions: Vec<String>,
    max_files: usize,
    max_file_bytes: usize,
}

impl GitRepoLoader {
    /// Creates a loader for the repository at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            extensions: DEFAULT_EXTENSIONS
                .iter()
                .map(|extension| extension.to_string())
                .collect(),
            max_files: 1_000,
            max_file_bytes: 1024 * 1024,
        }
    }

    /// Replaces the extension allowlist (lowercase, without the dot).
    pub fn with_extensions<I, S>(mut self, extensions: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extensions = extensions
            .into_iter()
            .map(|extension| {
                extension
                    .into()
                    .trim_start_matches('.')
                    .to_ascii_lowercase()
            })
            .collect();
        self
    }

    /// Caps the number of files read (at least 1).
    pub fn with_max_files(mut self, max_files: usize) -> Self {
        self.max_files = max_files.max(1);
        self
    }

    /// Caps the bytes read per file (default 1 MiB).
    pub fn with_max_file_bytes(mut self, max_file_bytes: usize) -> Self {
        self.max_file_bytes = max_file_bytes.max(1);
        self
    }
}

fn walk(
    root: &Path,
    extensions: &[String],
    max_files: usize,
    max_file_bytes: usize,
) -> Vec<Document> {
    let mut documents = Vec::new();
    let mut queue = vec![root.to_path_buf()];
    // FA-100: repository identity used in every document id. It is the path
    // exactly as the caller supplied it (not canonicalized), so a relative
    // root stays relative.
    let repo_source = root.to_string_lossy().to_string();

    while let Some(dir) = queue.pop() {
        if documents.len() >= max_files {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if file_type.is_dir() {
                if SKIP_DIRS.contains(&name.as_str()) || name.starts_with('.') {
                    continue;
                }
                queue.push(path);
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            let extension = path
                .extension()
                .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if !extensions.iter().any(|allowed| allowed == &extension) {
                continue;
            }
            let metadata = match std::fs::metadata(&path) {
                Ok(metadata) => metadata,
                Err(_) => continue,
            };
            if metadata.len() as usize > max_file_bytes {
                continue;
            }
            let bytes = match std::fs::read(&path) {
                Ok(bytes) => bytes,
                Err(_) => continue,
            };
            let content = String::from_utf8_lossy(&bytes).into_owned();
            if content.trim().is_empty() {
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .map(|relative| relative.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| path.to_string_lossy().to_string());
            documents.push(
                Document::new(content)
                    // FA-100: include the repository identity in addition to
                    // the relative path so two repositories with the same
                    // layout do not overwrite each other.
                    .with_id(super::source_document_id("git", &repo_source, &relative))
                    .with_metadata("source", repo_source.clone())
                    .with_metadata("path", relative)
                    .with_metadata("extension", extension),
            );
            if documents.len() >= max_files {
                break;
            }
        }
    }

    documents.sort_by(|left, right| {
        left.metadata["path"]
            .as_str()
            .unwrap_or_default()
            .cmp(right.metadata["path"].as_str().unwrap_or_default())
    });
    documents
}

#[async_trait]
impl DocumentLoader for GitRepoLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        if !self.root.exists() {
            return Err(LoaderError::Other(format!(
                "repository path does not exist: {}",
                self.root.display()
            )));
        }
        let root = self.root.clone();
        let extensions = self.extensions.clone();
        let max_files = self.max_files;
        let max_file_bytes = self.max_file_bytes;
        tokio::task::spawn_blocking(move || walk(&root, &extensions, max_files, max_file_bytes))
            .await
            .map_err(|error| LoaderError::Other(format!("Git repository walk failed: {error}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn loads_text_files_and_skips_git_and_build_dirs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::create_dir_all(dir.path().join("target")).unwrap();
        std::fs::write(dir.path().join(".git/config"), "[core]").unwrap();
        std::fs::write(dir.path().join("target/debug.txt"), "artifact").unwrap();
        std::fs::write(dir.path().join("README.md"), "# Project").unwrap();
        std::fs::write(dir.path().join("src/lib.rs"), "pub fn f() {}").unwrap();
        std::fs::write(dir.path().join("logo.bin"), [0u8, 1, 2]).unwrap();

        let documents = GitRepoLoader::new(dir.path()).load().await.unwrap();
        let paths: Vec<&str> = documents
            .iter()
            .filter_map(|document| document.metadata["path"].as_str())
            .collect();
        assert_eq!(paths, vec!["README.md", "src/lib.rs"]);
        assert_eq!(documents[0].metadata["extension"], "md");
    }

    #[tokio::test]
    async fn caps_the_number_of_files() {
        let dir = tempfile::tempdir().unwrap();
        for index in 0..5 {
            std::fs::write(dir.path().join(format!("file{index}.md")), "x").unwrap();
        }
        let documents = GitRepoLoader::new(dir.path())
            .with_max_files(2)
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 2);
    }

    /// FA-100: identical relative paths in two repositories must not produce
    /// the same document id (which would overwrite one repository's content).
    #[tokio::test]
    async fn ids_distinguish_repositories_with_the_same_layout() {
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        std::fs::write(first.path().join("README.md"), "first repo").unwrap();
        std::fs::write(second.path().join("README.md"), "second repo").unwrap();

        let first_docs = GitRepoLoader::new(first.path()).load().await.unwrap();
        let second_docs = GitRepoLoader::new(second.path()).load().await.unwrap();

        assert_eq!(first_docs[0].metadata["path"], "README.md");
        assert_eq!(second_docs[0].metadata["path"], "README.md");
        assert_ne!(
            first_docs[0].id, second_docs[0].id,
            "repository identity must be part of the id"
        );
    }
}
