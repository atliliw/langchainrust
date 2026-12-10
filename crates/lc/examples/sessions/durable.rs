//! What: event-sourced session with a durable file checkpoint, recovery and fork.
//! Run: cargo run -p langchainrust --example sessions_durable
//! Env: OPENAI_API_KEY (optional: OPENAI_MODEL)

use std::sync::Arc;

use langchainrust::sessions::{EventSessionManager, FileCheckpoint, FileEventStore};
use langchainrust::{OpenAIChat, OpenAIConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A private directory keeps repeated runs independent without deleting data
    // from another invocation or a pre-existing path in the system temp dir.
    let temporary_root = tempfile::tempdir()?;
    let root = temporary_root.path();
    let event_dir = root.join("events");
    let checkpoint_dir = root.join("checkpoints");

    let store = Arc::new(FileEventStore::new(event_dir.clone()));
    let manager = EventSessionManager::new(store)
        .with_checkpoint(Arc::new(FileCheckpoint::new(checkpoint_dir.clone())));

    let llm = OpenAIChat::new(OpenAIConfig::from_env_result()?);
    let session_id = manager.create_session().await?;

    let reply = manager
        .chat(&session_id, &llm, "Hello, remember this turn.".to_string())
        .await?;
    println!("reply: {reply}");

    let history = manager.history(&session_id).await?;
    println!("history: {} messages", history.len());

    // Persist a snapshot, then drop the manager to simulate a process restart.
    manager.save_checkpoint(&session_id).await?;
    drop(manager);

    // Reopen the SAME event directory and checkpoint directory as a new process.
    let reopened_store = Arc::new(FileEventStore::new(event_dir.clone()));
    let reopened = EventSessionManager::new(reopened_store)
        .with_checkpoint(Arc::new(FileCheckpoint::new(checkpoint_dir.clone())));
    let recovered = reopened.recover_session(&session_id).await?;
    println!(
        "recovered after restart: {} messages",
        recovered.messages.len()
    );

    // Fork a branch from the recovered state without touching the trunk.
    let forked = reopened
        .fork_session(&session_id, "experiment", None)
        .await?;
    let forked_history = forked.history(&session_id).await?;
    println!("forked branch: {} messages", forked_history.len());

    Ok(())
}
