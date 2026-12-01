//! Connector tools (D4): Git working tree + S3/GCS object fetch.
//!
//! The Git path runs offline. The S3/GCS tools go through the shared SSRF
//! guard; the example shows a loopback URL being rejected before any request.
//!
//! # Run
//! ```bash
//! cargo run --example connectors
//! ```

use langchainrust::{GcsGetTool, GitFilesInput, GitFilesTool, S3GetInput, S3GetTool, Tool};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    std::fs::create_dir_all(dir.path().join("src"))?;
    std::fs::create_dir_all(dir.path().join(".git"))?;
    std::fs::write(dir.path().join(".git/config"), "[core]")?;
    std::fs::write(dir.path().join("README.md"), "# Demo")?;
    std::fs::write(
        dir.path().join("src/lib.rs"),
        "pub fn answer() -> u32 { 42 }",
    )?;

    let git = GitFilesTool
        .invoke(GitFilesInput {
            path: dir.path().to_string_lossy().to_string(),
            extensions: None,
            max_files: None,
            max_file_bytes: None,
        })
        .await?;
    println!(
        "git files: {:?}",
        git.files
            .iter()
            .map(|file| file.path.as_str())
            .collect::<Vec<_>>()
    );

    let rejected = S3GetTool
        .invoke(S3GetInput {
            url: "http://127.0.0.1/object.txt".to_string(),
            max_bytes: None,
        })
        .await
        .unwrap_err();
    println!("s3 loopback rejected: {}", rejected);

    println!(
        "gcs url: {}",
        langchainrust::gcs_object_url("bucket", "folder/report one.txt")
    );
    let _ = GcsGetTool::args_schema(&GcsGetTool);
    Ok(())
}
