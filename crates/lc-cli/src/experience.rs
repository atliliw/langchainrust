//! `lc experience` and `lc feedback` commands (0.36.0).

use std::path::Path;

use langchainrust::{
    ExperienceScope, ExperienceStore, FeedbackStore, FileExperienceStore, FileFeedbackStore,
};

/// Lists active experience in an optional scope.
pub async fn list(
    dir: &Path,
    project: Option<&str>,
    user: Option<&str>,
    all: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = FileExperienceStore::new(dir)?;
    let scope = ExperienceScope {
        project: project.map(str::to_string),
        user: user.map(str::to_string),
        ..Default::default()
    };
    let records = if all {
        let mut records = store.list_all().await?;
        records.retain(|record| {
            project.is_none_or(|project| record.scope.project.as_deref() == Some(project))
                && user.is_none_or(|user| record.scope.user.as_deref() == Some(user))
        });
        records
    } else {
        store.query_active(&scope, 100).await?
    };
    for record in records {
        println!(
            "{} v{} rev{} {:?} {}",
            record.id, record.version, record.revision, record.state, record.content
        );
    }
    Ok(())
}

/// Shows one version.
pub async fn show(dir: &Path, id: &str, version: u64) -> Result<(), Box<dyn std::error::Error>> {
    let store = FileExperienceStore::new(dir)?;
    match store.get(id, version).await? {
        Some(record) => {
            println!("{record:#?}");
            Ok(())
        }
        None => Err(format!("experience {id} v{version} not found").into()),
    }
}

/// Activates a validated version.
pub async fn activate(
    dir: &Path,
    id: &str,
    version: u64,
    revision: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = FileExperienceStore::new(dir)?;
    let record = store.activate(id, version, revision).await?;
    println!(
        "activated {} v{} rev{}",
        record.id, record.version, record.revision
    );
    Ok(())
}

/// Revokes a version.
pub async fn revoke(
    dir: &Path,
    id: &str,
    version: u64,
    revision: u64,
    reason: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = FileExperienceStore::new(dir)?;
    let record = store.revoke(id, version, reason, revision).await?;
    println!(
        "revoked {} v{} rev{}: {reason}",
        record.id, record.version, record.revision
    );
    Ok(())
}

/// Lists feedback for one run or all runs in the directory.
pub async fn feedback_list(
    dir: &Path,
    run_id: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = FileFeedbackStore::new(dir)?;
    let records = match run_id {
        Some(run_id) => store.list_for_run(run_id).await?,
        None => store.list_all().await?,
    };
    for record in records {
        println!(
            "{} {:?} {:?} {}",
            record.feedback_id, record.target, record.kind, record.raw_payload
        );
    }
    Ok(())
}
