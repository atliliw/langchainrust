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
///
/// Retention policies must preserve this event for the lifetime of the run
/// record: multi-tenant authorization derives ownership solely from the first
/// such event, so pruning it makes an owned run look legacy/ownerless.
pub const RUN_OWNERSHIP_EVENT: &str = "run_ownership";

/// Journal marker written when a persisted ownership event could not be paired
/// with an enqueued run (creation failed/aborted). It clears the orphan
/// ownership so a retry can create the run again.
pub const RUN_OWNERSHIP_ABORTED_EVENT: &str = "run_ownership_aborted";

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

/// Result of resolving request authentication under a configured identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdentityResolution {
    /// No identity source is configured (legacy single-tenant compatibility).
    Anonymous,
    /// Trusted authentication resolved to a principal.
    Authenticated(Principal),
    /// Identity is configured but credentials are missing, malformed or unknown.
    Invalid,
}

impl IdentityConfig {
    /// Whether the host configured any trusted identity source (bearer token
    /// mapping or trusted proxy headers).
    pub fn is_configured(&self) -> bool {
        !self.principals_by_token.is_empty()
            || (self.trusted_tenant_header.is_some() && self.trusted_subject_header.is_some())
    }

    /// Resolves authentication without collapsing failures into "anonymous".
    ///
    /// - no configured identity source -> `Anonymous` (legacy compatibility);
    /// - configured source + valid credential -> `Authenticated`;
    /// - configured source + missing/unknown/malformed credential -> `Invalid`
    ///   (callers must reject with 401/403 even in single-tenant mode).
    pub fn resolve(&self, headers: &HeaderMap) -> IdentityResolution {
        if !self.is_configured() {
            return IdentityResolution::Anonymous;
        }
        match self.resolve_headers(headers) {
            Some(principal) => IdentityResolution::Authenticated(principal),
            None => IdentityResolution::Invalid,
        }
    }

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
    /// proxy headers when no `Authorization` header is present. An
    /// `Authorization` header that does not resolve to a known principal is
    /// rejected (fail-closed) instead of falling back to proxy headers.
    /// Arbitrary client headers are ignored unless the host explicitly
    /// configured them as trusted.
    pub fn resolve_headers(&self, headers: &HeaderMap) -> Option<Principal> {
        if let Some(authorization) = headers.get("authorization") {
            let Some(token) = authorization
                .to_str()
                .ok()
                .and_then(|value| {
                    let (scheme, token) = value.trim().split_once(char::is_whitespace)?;
                    scheme
                        .eq_ignore_ascii_case("bearer")
                        .then_some(token.trim())
                })
                .filter(|value| !value.is_empty())
            else {
                return None;
            };
            let mut matched: Option<&Principal> = None;
            for (candidate, principal) in &self.principals_by_token {
                // Compare every entry so unknown-token timing does not depend
                // on map iteration order or prefix length.
                let equal = lc_core::constant_time_eq(candidate, token);
                if equal && matched.is_none() {
                    matched = Some(principal);
                }
            }
            return matched
                .filter(|principal| valid_principal(principal))
                .cloned();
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
        let principal = Principal::new(tenant, subject);
        valid_principal(&principal).then_some(principal)
    }
}

fn valid_principal(principal: &Principal) -> bool {
    !principal.tenant_id.trim().is_empty() && !principal.subject.trim().is_empty()
}

/// Serializes ownership for the journal custom event.
pub fn ownership_payload(ownership: &RunOwnership) -> Value {
    json!({
        "tenant_id": ownership.tenant_id,
        "owner": ownership.owner,
    })
}

/// Reads the persisted ownership from journal events (first write wins, so a
/// later appended ownership event cannot hijack an already-owned run).
pub fn ownership_from_events(events: &[RunEvent]) -> Option<RunOwnership> {
    let mut owner: Option<RunOwnership> = None;
    for event in events {
        match &event.event {
            RunEventKind::Custom { name, payload } if name == RUN_OWNERSHIP_EVENT => {
                if owner.is_none() {
                    if let (Some(tenant_id), Some(subject)) = (
                        payload
                            .get("tenant_id")
                            .and_then(Value::as_str)
                            .filter(|value| !value.is_empty()),
                        payload
                            .get("owner")
                            .and_then(Value::as_str)
                            .filter(|value| !value.is_empty()),
                    ) {
                        owner = Some(RunOwnership::new(tenant_id, subject));
                    }
                }
            }
            RunEventKind::Custom { name, .. } if name == RUN_OWNERSHIP_ABORTED_EVENT => {
                // An aborted creation clears the orphan ownership so a retry can
                // persist a fresh owner.
                owner = None;
            }
            _ => {}
        }
    }
    owner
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

    #[test]
    fn unknown_bearer_token_fails_closed_instead_of_using_proxy_headers() {
        let config = IdentityConfig::new()
            .with_principal("tok-a", Principal::new("tenant-a", "alice"))
            .with_trusted_headers("x-tenant", "x-subject");
        let headers = headers(&[
            ("authorization", "Bearer unknown-token"),
            ("x-tenant", "tenant-spoof"),
            ("x-subject", "mallory"),
        ]);
        assert_eq!(config.resolve_headers(&headers), None);
    }

    #[test]
    fn bearer_scheme_is_case_insensitive() {
        let config =
            IdentityConfig::new().with_principal("tok-a", Principal::new("tenant-a", "alice"));
        for header in ["bearer tok-a", "BEARER tok-a", "BeArEr   tok-a"] {
            assert_eq!(
                config.resolve_headers(&headers(&[("authorization", header)])),
                Some(Principal::new("tenant-a", "alice")),
                "header: {header}"
            );
        }
        assert_eq!(
            config.resolve_headers(&headers(&[("authorization", "Basic tok-a")])),
            None
        );
    }

    #[test]
    fn aborted_ownership_clears_orphan_and_allows_new_owner() {
        let event = |seq: u64, name: &str, owner: Option<&str>| RunEvent {
            run_id: "run-1".to_string(),
            root_run_id: "run-1".to_string(),
            parent_run_id: None,
            seq,
            at_ms: 1,
            event: RunEventKind::Custom {
                name: name.to_string(),
                payload: owner
                    .map(|owner| json!({"tenant_id": "tenant-a", "owner": owner}))
                    .unwrap_or_else(|| json!({"reason": "enqueue failed"})),
            },
        };
        let events = vec![
            event(0, RUN_OWNERSHIP_EVENT, Some("alice")),
            event(1, RUN_OWNERSHIP_ABORTED_EVENT, None),
        ];
        assert_eq!(ownership_from_events(&events), None);
        let events = vec![
            event(0, RUN_OWNERSHIP_EVENT, Some("alice")),
            event(1, RUN_OWNERSHIP_ABORTED_EVENT, None),
            event(2, RUN_OWNERSHIP_EVENT, Some("bob")),
        ];
        assert_eq!(
            ownership_from_events(&events),
            Some(RunOwnership::new("tenant-a", "bob"))
        );
    }

    #[test]
    fn empty_principal_components_are_rejected() {
        let config = IdentityConfig::new()
            .with_principal("tok-empty", Principal::new("", "alice"))
            .with_principal("tok-blank", Principal::new("tenant-a", "   "))
            .with_trusted_headers("x-tenant", "x-subject");
        assert_eq!(
            config.resolve_headers(&headers(&[("authorization", "Bearer tok-empty")])),
            None
        );
        assert_eq!(
            config.resolve_headers(&headers(&[("authorization", "Bearer tok-blank")])),
            None
        );
        assert_eq!(
            config.resolve_headers(&headers(&[("x-tenant", " "), ("x-subject", "s")])),
            None
        );
    }
}
