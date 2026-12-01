//! Email tool (D4): parse an EML message offline.
//!
//! # Run
//! ```bash
//! cargo run --example email_read
//! ```

use langchainrust::{EmailTool, EmailToolInput, Tool};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("note.eml");
    std::fs::write(
        &path,
        "Subject: Release plan\nFrom: a@example.com\nTo: b@example.com\n\nRAPTOR ships today.\n",
    )?;

    let output = EmailTool
        .invoke(EmailToolInput {
            path: path.to_string_lossy().to_string(),
            max_messages: None,
        })
        .await?;
    println!(
        "{} message(s), subject={:?}, body={:?}",
        output.messages.len(),
        output.messages[0].subject,
        output.messages[0].body
    );
    Ok(())
}
