//! Shared checks for verified application and managed task repairs.
use sha2::{Digest, Sha256};

/// Validate one proposed retry and return only its non-reversible progress marker.
/// Hosts should include stable evidence versions in the safe diagnostic if the
/// underlying resource can change independently of the candidate.
pub fn checked_repair(
    verifier: &str,
    repairs: u32,
    limit: u32,
    previous: Option<&str>,
    candidate: Option<&str>,
    diagnostic: &str,
) -> Result<String, String> {
    if diagnostic.trim().is_empty() || diagnostic.len() > 8192 {
        return Err("expected a nonempty diagnostic of at most 8192 bytes".into());
    }
    if repairs >= limit {
        return Err("correction budget exhausted without verification".into());
    }
    let mut hash = Sha256::new();
    hash.update(b"correction/v1");
    hash.update([u8::from(candidate.is_some())]);
    for field in [verifier, candidate.unwrap_or_default(), diagnostic] {
        hash.update((field.len() as u64).to_be_bytes());
        hash.update(field.as_bytes());
    }
    let fingerprint = format!("{:x}", hash.finalize());
    if previous == Some(fingerprint.as_str()) {
        return Err("correction made no progress: unchanged candidate and evidence; review the task or use an authorized alternative".into());
    }
    Ok(fingerprint)
}

/// A successful verifier must identify both the checked artifact and evidence.
pub fn check_evidence(resource: &str, evidence: &str) -> Result<(), String> {
    if resource.trim().is_empty() || evidence.trim().is_empty() {
        return Err("missing verification evidence".into());
    }
    Ok(())
}
