//! Real-browser example (D2): launch headless Chrome, wait, click, screenshot.
//!
//! Requires Chrome/Chromium (or `CHROME_PATH`). The example skips with a
//! message when no browser is installed.
//!
//! # Run
//! ```bash
//! cargo run --features browser-cdp --example browser_actions
//! ```

use std::time::Duration;

use langchainrust::{BrowserInput, CdpBrowserTool, ChromeLauncher, Tool};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Some(launcher) = ChromeLauncher::find() else {
        println!("Chrome/Chromium not found; set CHROME_PATH to run this example.");
        return Ok(());
    };
    let session = launcher.with_headless(true).launch().await?;
    println!("browser debugger: {}", session.debugger_url());

    let tool = CdpBrowserTool::connect(session.debugger_url()).await?;

    let navigated = tool
        .invoke(BrowserInput {
            operation: "navigate".into(),
            url: "https://example.com".into(),
            ..Default::default()
        })
        .await?;
    println!("title: {:?}", navigated.title);

    let waited = tool
        .invoke(BrowserInput {
            operation: "wait_for".into(),
            selector: Some("body".into()),
            timeout_ms: Some(5_000),
            ..Default::default()
        })
        .await?;
    println!("body ready: {:?}", waited.found);
    let body_wait = tool
        .invoke(BrowserInput {
            operation: "wait_for".into(),
            selector: Some("body".into()),
            timeout_ms: Some(2_000),
            ..Default::default()
        })
        .await?;
    let text_wait = tool
        .invoke(BrowserInput {
            operation: "wait_for".into(),
            text: Some("domain".into()),
            timeout_ms: Some(2_000),
            ..Default::default()
        })
        .await?;
    println!(
        "body ready: {:?}, text ready: {:?}",
        body_wait.found, text_wait.found
    );

    let page = tool
        .invoke(BrowserInput {
            operation: "extract_text".into(),
            url: "https://example.com".into(),
            ..Default::default()
        })
        .await?;
    println!(
        "page text: {:?}",
        page.text
            .as_deref()
            .unwrap_or("")
            .chars()
            .take(160)
            .collect::<String>()
    );

    let clicked = tool
        .invoke(BrowserInput {
            operation: "click".into(),
            selector: Some("a".into()),
            ..Default::default()
        })
        .await?;
    println!("clicked link: {}", clicked.operation);
    tokio::time::sleep(Duration::from_millis(500)).await;

    let shot = tool
        .invoke(BrowserInput {
            operation: "screenshot".into(),
            full_page: Some(true),
            ..Default::default()
        })
        .await?;
    println!(
        "screenshot: {} base64 chars",
        shot.screenshot_base64.as_deref().unwrap_or("").len()
    );

    tool.invoke(BrowserInput {
        operation: "close".into(),
        ..Default::default()
    })
    .await?;
    session.close().await?;
    Ok(())
}
