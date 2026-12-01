//! Cloud object-store and repository connectors as agent tools (D4).
//!
//! - [`S3GetTool`] — fetch a public/presigned S3 object URL as text.
//! - [`GcsGetTool`] — fetch a public GCS object by bucket + object path.
//! - [`GitFilesTool`] — read source/documentation files from a checked-out
//!   repository (no `git` binary, no network).
//!
//! All HTTP goes through the shared `lc-core` SSRF guard (private ranges
//! rejected, IPs pinned, redirects checked) and the response is size-capped.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ssrf::{guarded_get, read_body_bounded, MAX_FETCH_BYTES};
use lc_core::tools::{BaseTool, Tool, ToolError};

const DEFAULT_MAX_BYTES: usize = 1_000_000;

fn capped(max_bytes: Option<usize>) -> usize {
    max_bytes
        .unwrap_or(DEFAULT_MAX_BYTES)
        .clamp(1, MAX_FETCH_BYTES)
}

async fn fetch_object(url: &str, max_bytes: Option<usize>) -> Result<ObjectOutput, ToolError> {
    let response = guarded_get(url, true, Some(std::time::Duration::from_secs(30))).await?;
    let status = response.status();
    if !status.is_success() {
        return Err(ToolError::ExecutionFailed(format!(
            "HTTP error {status} for {url}"
        )));
    }
    let (text, truncated) = read_body_bounded(response, capped(max_bytes)).await?;
    Ok(ObjectOutput {
        url: url.to_string(),
        bytes: text.len(),
        truncated,
        text,
    })
}

/// Output of the object-store tools.
#[derive(Debug, Serialize)]
pub struct ObjectOutput {
    /// Requested URL.
    pub url: String,
    /// Number of text bytes returned.
    pub bytes: usize,
    /// Whether the object exceeded the byte cap.
    pub truncated: bool,
    /// Object text.
    pub text: String,
}

// ── S3 ─────────────────────────────────────────────────────────────────────

/// Input for [`S3GetTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct S3GetInput {
    /// Public or presigned S3 object URL.
    pub url: String,
    /// Byte cap (default 1 MB, max 10 MB).
    pub max_bytes: Option<usize>,
}

/// Fetches a public/presigned S3 object.
#[derive(Debug, Default)]
pub struct S3GetTool;

#[async_trait]
impl Tool for S3GetTool {
    type Input = S3GetInput;
    type Output = ObjectOutput;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        fetch_object(&input.url, input.max_bytes).await
    }
}

#[async_trait]
impl BaseTool for S3GetTool {
    fn name(&self) -> &str {
        "s3_get"
    }

    fn description(&self) -> &str {
        "Fetch a public or presigned S3 object as text. Input: {\"url\": \"https://...\", \"max_bytes\": 1000000}. SigV4 signing is not built in — use a presigned URL."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: S3GetInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        let output = self.invoke(parsed).await?;
        Ok(format!(
            "URL: {}\nbytes: {}{}\n\n{}",
            output.url,
            output.bytes,
            if output.truncated { " (truncated)" } else { "" },
            output.text
        ))
    }
}

// ── GCS ────────────────────────────────────────────────────────────────────

/// Input for [`GcsGetTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct GcsGetInput {
    /// Bucket name.
    pub bucket: String,
    /// Object path inside the bucket.
    pub object: String,
    /// Byte cap (default 1 MB, max 10 MB).
    pub max_bytes: Option<usize>,
}

/// Fetches a public GCS object.
#[derive(Debug, Default)]
pub struct GcsGetTool;

/// Builds the public GCS object URL, percent-encoding the object path.
pub fn gcs_object_url(bucket: &str, object: &str) -> String {
    let mut encoded = String::with_capacity(object.len());
    for byte in object.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                encoded.push(byte as char)
            }
            other => encoded.push_str(&format!("%{other:02X}")),
        }
    }
    format!("https://storage.googleapis.com/{bucket}/{encoded}")
}

#[async_trait]
impl Tool for GcsGetTool {
    type Input = GcsGetInput;
    type Output = ObjectOutput;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        let url = gcs_object_url(&input.bucket, &input.object);
        fetch_object(&url, input.max_bytes).await
    }
}

#[async_trait]
impl BaseTool for GcsGetTool {
    fn name(&self) -> &str {
        "gcs_get"
    }

    fn description(&self) -> &str {
        "Fetch a public Google Cloud Storage object as text. Input: {\"bucket\": \"...\", \"object\": \"path/file.txt\", \"max_bytes\": 1000000}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: GcsGetInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        let output = self.invoke(parsed).await?;
        Ok(format!(
            "URL: {}\nbytes: {}{}\n\n{}",
            output.url,
            output.bytes,
            if output.truncated { " (truncated)" } else { "" },
            output.text
        ))
    }
}

// ── Git working tree ───────────────────────────────────────────────────────

const SKIP_DIRS: [&str; 7] = [
    ".git",
    "target",
    "node_modules",
    "vendor",
    "dist",
    "build",
    ".idea",
];
const DEFAULT_EXTENSIONS: [&str; 14] = [
    "md", "txt", "rst", "rs", "toml", "json", "yaml", "yml", "py", "js", "ts", "go", "java", "c",
];

/// Input for [`GitFilesTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct GitFilesInput {
    /// Repository root (working tree).
    pub path: String,
    /// Extension allowlist without dots (defaults to common source/docs).
    pub extensions: Option<Vec<String>>,
    /// Maximum files returned (default 100, max 1000).
    pub max_files: Option<usize>,
    /// Per-file byte cap (default 256 KiB).
    pub max_file_bytes: Option<usize>,
}

/// One file read from the repository.
#[derive(Debug, Serialize)]
pub struct GitFileEntry {
    /// Path relative to the repository root.
    pub path: String,
    /// File text (lossily decoded).
    pub content: String,
}

/// Output of [`GitFilesTool`].
#[derive(Debug, Serialize)]
pub struct GitFilesOutput {
    /// Repository root.
    pub root: String,
    /// Files read, sorted by path.
    pub files: Vec<GitFileEntry>,
    /// Files skipped because of size/extension/encoding.
    pub skipped: usize,
}

fn collect_files(
    root: &Path,
    extensions: &[String],
    max_files: usize,
    max_file_bytes: usize,
) -> (Vec<GitFileEntry>, usize) {
    let mut files = Vec::new();
    let mut skipped = 0usize;
    let mut queue = vec![root.to_path_buf()];

    while let Some(dir) = queue.pop() {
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
                skipped += 1;
                continue;
            }
            let Ok(metadata) = std::fs::metadata(&path) else {
                skipped += 1;
                continue;
            };
            if metadata.len() as usize > max_file_bytes {
                skipped += 1;
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                skipped += 1;
                continue;
            };
            let content = String::from_utf8_lossy(&bytes).into_owned();
            if content.trim().is_empty() {
                skipped += 1;
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .map(|relative| relative.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| path.to_string_lossy().to_string());
            files.push(GitFileEntry {
                path: relative,
                content,
            });
            if files.len() >= max_files {
                break;
            }
        }
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));
    (files, skipped)
}

/// Reads text files from a checked-out Git repository.
#[derive(Debug, Default)]
pub struct GitFilesTool;

#[async_trait]
impl Tool for GitFilesTool {
    type Input = GitFilesInput;
    type Output = GitFilesOutput;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        let root = PathBuf::from(&input.path);
        if !root.exists() {
            return Err(ToolError::InvalidInput(format!(
                "repository path does not exist: {}",
                input.path
            )));
        }
        let extensions: Vec<String> = input
            .extensions
            .unwrap_or_else(|| DEFAULT_EXTENSIONS.iter().map(|e| e.to_string()).collect())
            .into_iter()
            .map(|extension| extension.trim_start_matches('.').to_ascii_lowercase())
            .collect();
        let max_files = input.max_files.unwrap_or(100).clamp(1, 1_000);
        let max_file_bytes = input.max_file_bytes.unwrap_or(256 * 1024).max(1);
        let root_clone = root.clone();
        let (files, skipped) = tokio::task::spawn_blocking(move || {
            collect_files(&root_clone, &extensions, max_files, max_file_bytes)
        })
        .await
        .map_err(|error| ToolError::ExecutionFailed(format!("repository walk failed: {error}")))?;
        Ok(GitFilesOutput {
            root: root.to_string_lossy().to_string(),
            files,
            skipped,
        })
    }
}

#[async_trait]
impl BaseTool for GitFilesTool {
    fn name(&self) -> &str {
        "git_files"
    }

    fn description(&self) -> &str {
        "Read source/documentation files from a checked-out Git repository (no network). Input: {\"path\": \"/repo\", \"extensions\": [\"rs\"], \"max_files\": 100}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: GitFilesInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        let output = self.invoke(parsed).await?;
        serde_json::to_string_pretty(&output)
            .map_err(|e| ToolError::ExecutionFailed(format!("serialization failed: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gcs_urls_are_percent_encoded() {
        assert_eq!(
            gcs_object_url("bucket", "folder/report one.txt"),
            "https://storage.googleapis.com/bucket/folder/report%20one.txt"
        );
    }

    #[tokio::test]
    async fn object_tools_reject_loopback_targets() {
        let error = S3GetTool
            .invoke(S3GetInput {
                url: "http://127.0.0.1/object.txt".to_string(),
                max_bytes: None,
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("SSRF"), "{error}");
    }

    #[tokio::test]
    async fn git_tool_reads_text_files_and_skips_git() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".git/config"), "[core]").unwrap();
        std::fs::write(dir.path().join("README.md"), "# Repo").unwrap();
        std::fs::write(dir.path().join("src/lib.rs"), "pub fn f() {}").unwrap();
        std::fs::write(dir.path().join("logo.bin"), [0u8, 1, 2]).unwrap();

        let output = GitFilesTool
            .invoke(GitFilesInput {
                path: dir.path().to_string_lossy().to_string(),
                extensions: None,
                max_files: None,
                max_file_bytes: None,
            })
            .await
            .unwrap();
        let paths: Vec<&str> = output.files.iter().map(|file| file.path.as_str()).collect();
        assert_eq!(paths, vec!["README.md", "src/lib.rs"]);
    }
}
