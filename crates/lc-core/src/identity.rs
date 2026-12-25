//! Authenticated principal and run ownership (0.37.0).
//!
//! The single shared identity model used by `lc-runtime`, `lc-mcp` and
//! `lc-a2a`. Authentication layers resolve an authenticated caller into a
//! [`Principal`]; newly created runs persist [`RunOwnership`]. Single-tenant
//! deployments may keep legacy ownerless runs; multi-tenant deployments must
//! authorize every read/control/report/event access by ownership.

use serde::{Deserialize, Serialize};

/// Authenticated caller identity from a trusted authentication context.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Principal {
    /// Tenant/account id.
    pub tenant_id: String,
    /// Subject/principal id within the tenant.
    pub subject: String,
}

impl Principal {
    /// Creates a principal.
    pub fn new(tenant_id: impl Into<String>, subject: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            subject: subject.into(),
        }
    }

    /// Returns the run ownership derived from this principal.
    pub fn ownership(&self) -> RunOwnership {
        RunOwnership {
            tenant_id: self.tenant_id.clone(),
            owner: self.subject.clone(),
        }
    }
}

/// Denormalized ownership stored with a run/record for authorization checks.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunOwnership {
    /// Tenant/account id.
    pub tenant_id: String,
    /// Owner/subject id.
    pub owner: String,
}

impl RunOwnership {
    /// Creates ownership from tenant and owner ids.
    pub fn new(tenant_id: impl Into<String>, owner: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            owner: owner.into(),
        }
    }

    /// Whether `principal` owns this record.
    pub fn is_owned_by(&self, principal: &Principal) -> bool {
        self.tenant_id == principal.tenant_id && self.owner == principal.subject
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn principal_maps_to_ownership() {
        let principal = Principal::new("tenant-a", "alice");
        let ownership = principal.ownership();
        assert!(ownership.is_owned_by(&principal));
        assert!(!ownership.is_owned_by(&Principal::new("tenant-a", "bob")));
        assert!(!ownership.is_owned_by(&Principal::new("tenant-b", "alice")));
    }
}
