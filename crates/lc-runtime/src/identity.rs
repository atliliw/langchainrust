//! Runtime identity and run ownership configuration (0.37.0).
//!
//! Single-tenant deployments keep the legacy behavior: unowned runs are
//! readable/controllable by any service-authorized caller. Multi-tenant mode
//! is explicitly enabled with `RunService::with_multi_tenant`; principals are
//! resolved only from trusted authentication context (configured bearer token
//! mappings or host proxy headers) and every run access is checked against the
//! persisted [`RunOwnership`].

use std::collections::HashMap;

use axum::http::HeaderMap;
use lc_core::{Principal, RunOwnership};
use serde_json::{json, Value};

use lc_agents::durable::{RunEvent, RunEventKind};

/// Journal custom event name carrying a run's persisted ownership.
pub const RUN_OWNERSHIP_EVENT: &str = "run_ownership";

/// Runtime identity configuration.
#[derive(Debug, Clone, Default)]
pub struct IdentityConfig {
    /// Enables per-run ownership checks and requires a principal for new and
    /// existing runs. Defaults to `false` (single-tenant compatible).
    pub multi_tenant: bool,
    /// Trusted bearer-token -> principal mapping. The token itself is never
    /// logged or persisted.
    pub principals_by_token: HashMap<String, Principal>,
    /// Optional trusted header pair set by a host proxy (tenant, subject).
    pub trusted_tenant_header: Option<String>,
    /// Optional trusted header pair set by a host proxy (tenant, subject).
    pub trusted_subject_header: Option<String>,
}

impl IdentityConfig {
    /// Creates a single-tenant configuration (default).
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables multi-tenant ownership enforcement.
    pub fn multi_tenant(mut self, enabled: bool) -> Self {
        self.multi_tenant = enabled;
        self
    }

    /// Registers a trusted bearer token for `principal`.
    pub fn with_principal(mut self, token: impl Into<String>, principal: Principal) -> Self {
        self.principals_by_token.insert(token.into(), principal);
        self
    }

    /// Configures trusted proxy headers carrying tenant and subject.
    pub fn with_trusted_headers(
        mut self,
        tenant_header: impl Into<String>,
        subject_header: impl Into<String>,
    ) -> Self {
        self.trusted_tenant_header = Some(tenant_header.into());
        self.trusted_subject_header = Some(subject_header.into());
        self
    }

    /// Resolves a principal from trusted authentication context only.
    ///
    /// Precedence: configured bearer token mapping, then configured trusted
    /// proxy headers. Arbitrary client headers are ignored unless the host
    /// explicitly configured them as trusted.
    pub fn resolve_headers(&self, headers: &HeaderMap) -> Option<Principal> {
        if let Some(token) = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
        {
            if let Some(principal) = self.principals_by_token.get(token) {
                return Some(principal.clone());
            }
        }
        let tenant_header = self.trusted_tenant_header.as_deref()?;
        let subject_header = self.trusted_subject_header.as_deref()?;
        let tenant = headers
            .get(tenant_header)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|value| !value.is_empty())?;
        let subject = headers
            .get(subject_header)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|value| !value.is_empty())?;
        Some(Principal::new(tenant, subject))
    }
}

/// Serializes ownership for the journal custom event.
pub fn ownership_payload(ownership: &RunOwnership) -> Value {
    json!({
        "tenant_id": ownership.tenant_id,
        "owner": ownership.owner,
    })
}

/// Reads the persisted ownership from journal events (last one wins).
pub fn ownership_from_events(events: &[RunEvent]) -> Option<RunOwnership> {
    events.iter().rev().find_map(|event| match &event.event {
        RunEventKind::Custom { name, payload } if name == RUN_OWNERSHIP_EVENT => {
            let tenant_id = payload
                .get("tenant_id")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())?;
            let owner = payload
                .get("owner")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())?;
            Some(RunOwnership::new(tenant_id, owner))
        }
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (key, value) in pairs {
            map.insert(
                axum::http::HeaderName::from_bytes(key.as_bytes()).unwrap(),
                axum::http::HeaderValue::from_str(value).unwrap(),
            );
        }
        map
    }

    #[test]
    fn resolves_token_and_trusted_headers_only() {
        let config = IdentityConfig::new()
            .with_principal("tok-a", Principal::new("tenant-a", "alice"))
            .with_trusted_headers("x-tenant", "x-subject");
        assert_eq!(
            config.resolve_headers(&headers(&[("authorization", "Bearer tok-a")])),
            Some(Principal::new("tenant-a", "alice"))
        );
        assert_eq!(
            config.resolve_headers(&headers(&[("x-tenant", "t1"), ("x-subject", "s1")])),
            Some(Principal::new("t1", "s1"))
        );
        // Client-supplied actor/header conventions are not trusted by default.
        let default = IdentityConfig::new();
        assert_eq!(
            default.resolve_headers(&headers(&[
                ("x-run-actor", "alice"),
                ("x-tenant", "t1"),
                ("x-subject", "s1")
            ])),
            None
        );
    }
}
