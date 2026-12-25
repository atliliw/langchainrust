//! B7: pluggable authenticators for the A2A server.
//!
//! Ownership is only ever *issued by the server*: an authenticated request is
//! stamped with the principal the authenticator resolves, and a client-supplied
//! `owner` in metadata is ignored on the authenticated boundary
//! (see [`super::A2AServer::handle_a2a_request_authenticated`]). This module
//! provides the trait to plug in an authenticator plus a default
//! [`StaticBearer`] implementation (constant-time comparison of a bearer
//! token — it does not fabricate JWT claims).
//!
//! The legacy [`A2AServer::with_auth_token`] / [`A2AServer::with_auth_identity`]
//! builders are convenience wrappers that configure a [`StaticBearer`].

use std::collections::HashMap;

use crate::client::signing::constant_time_eq;

/// A security identity the server assigns to an authenticated caller.
///
/// Backs owner-based task authorization (P1-4) and per-principal SSE
/// notification filtering. New multi-tenant integrations should map bearer
/// tokens to [`lc_core::Principal`] and register them with
/// [`super::A2AServer::with_auth_principal`]; the legacy owner-only constructors
/// keep `tenant_id = None`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Principal {
    owner: String,
    tenant_id: Option<String>,
}

impl Principal {
    /// Creates a legacy owner-only principal (single-tenant).
    pub fn from_owner(owner: impl Into<String>) -> Self {
        Self {
            owner: owner.into(),
            tenant_id: None,
        }
    }

    /// Attaches a tenant id.
    pub fn with_tenant_id(mut self, tenant_id: impl Into<String>) -> Self {
        self.tenant_id = Some(tenant_id.into());
        self
    }

    /// The owner/subject as a string.
    pub fn as_str(&self) -> &str {
        &self.owner
    }

    /// The tenant id, when this principal came from a multi-tenant identity.
    pub fn tenant_id(&self) -> Option<&str> {
        self.tenant_id.as_deref()
    }

    /// Converts from the shared `lc_core` principal model.
    pub fn from_core(principal: &lc_core::Principal) -> Self {
        Self {
            owner: principal.subject.clone(),
            tenant_id: Some(principal.tenant_id.clone()),
        }
    }

    /// Converts into the shared `lc_core` principal model (legacy principals
    /// without a tenant use `"default"` as the tenant).
    pub fn to_core(&self) -> lc_core::Principal {
        lc_core::Principal::new(
            self.tenant_id
                .clone()
                .unwrap_or_else(|| "default".to_string()),
            self.owner.clone(),
        )
    }
}

impl From<String> for Principal {
    fn from(s: String) -> Self {
        Self::from_owner(s)
    }
}

impl From<&str> for Principal {
    fn from(s: &str) -> Self {
        Self::from_owner(s)
    }
}

impl From<lc_core::Principal> for Principal {
    fn from(principal: lc_core::Principal) -> Self {
        Self::from_core(&principal)
    }
}

impl From<Principal> for lc_core::Principal {
    fn from(principal: Principal) -> Self {
        principal.to_core()
    }
}

/// A failed authentication attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    /// No credentials were presented but one is required.
    Required,
    /// The presented credential did not match.
    InvalidToken,
}

impl std::error::Error for AuthError {}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthError::Required => f.write_str("Authentication required"),
            AuthError::InvalidToken => f.write_str("Invalid authentication token"),
        }
    }
}

/// Identifies a caller from an HTTP `Authorization` bearer credential.
///
/// `Ok(Some(principal))` names an identity-bound caller; `Ok(None)` authenticates
/// a caller that carries no per-tenant identity (e.g. a shared system token);
/// `Err` rejects the request. Must be `Send + Sync` so it can be shared behind
/// an `Arc` across concurrent requests.
pub trait Authenticator: Send + Sync {
    /// Resolve a presented bearer token to a principal, if any.
    fn authenticate(&self, bearer: Option<&str>) -> Result<Option<Principal>, AuthError>;
}

/// The default authenticator: a bearer token allow-list.
///
/// Holds (a) one optional *shared* token that authenticates but names no
/// principal, and (b) any number of *identity* tokens, each mapping to the
/// owner principal it names. A token presented against an identity is compared
/// in **constant time** so the check does not leak the secret through
/// early-exit timing. No JWT claims are synthesized — this is a secret, not a
/// signed identity artifact.
#[derive(Debug, Default)]
pub struct StaticBearer {
    expected: Option<String>,
    identities: HashMap<String, Principal>,
}

impl StaticBearer {
    /// An empty bearer authenticator (no credentials configured).
    pub fn new() -> Self {
        Self::default()
    }

    /// Require a shared token that authenticates without naming a principal.
    pub fn with_shared_token(mut self, token: impl Into<String>) -> Self {
        self.expected = Some(token.into());
        self
    }

    /// Bind a token to a legacy owner-only principal.
    pub fn with_identity(mut self, token: impl Into<String>, principal: impl Into<String>) -> Self {
        self.identities
            .insert(token.into(), Principal::from_owner(principal.into()));
        self
    }

    /// Bind a token to a tenant-aware principal.
    pub fn with_principal(mut self, token: impl Into<String>, principal: Principal) -> Self {
        self.identities.insert(token.into(), principal);
        self
    }

    /// Whether any credential is configured.
    pub fn is_empty(&self) -> bool {
        self.expected.is_none() && self.identities.is_empty()
    }
}

impl Authenticator for StaticBearer {
    fn authenticate(&self, bearer: Option<&str>) -> Result<Option<Principal>, AuthError> {
        // Identity-bound tokens name the principal directly. Compare against
        // every registered token with constant-time equality instead of using
        // HashMap's non-constant-time lookup.
        if let Some(token) = bearer {
            let mut matched = None;
            for (registered, principal) in &self.identities {
                if constant_time_eq(token, registered) {
                    matched = Some(principal.clone());
                }
            }
            if let Some(principal) = matched {
                return Ok(Some(principal));
            }
        }
        if let Some(expected) = &self.expected {
            return match bearer {
                None => Err(AuthError::Required),
                Some(token) if constant_time_eq(token, expected) => Ok(None),
                Some(_) => Err(AuthError::InvalidToken),
            };
        }
        // Identity tokens configured but none matched: do not fall through to
        // "auth disabled" — the request is unauthenticated.
        if self.identities.is_empty() {
            Ok(None)
        } else {
            Err(AuthError::Required)
        }
    }
}
