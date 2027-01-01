//! Read a typed result without starting a worker or replaying a tool.
use super::{AgentApplication, ApplicationError};
use crate::{
    managed::{RunError, RunService},
    AuthPrincipal, RunEventKind,
};

/// Why a managed answer could not be returned.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ManagedOutputError {
    /// Authorization, journal or lookup failure.
    #[error(transparent)]
    Run(#[from] RunError),
    /// PostgreSQL authorization, storage or lookup failure.
    #[cfg(feature = "managed-postgres")]
    #[error(transparent)]
    Postgres(#[from] crate::managed::postgres::PostgresError),
    /// The persisted answer did not match the requested output type.
    #[error(transparent)]
    Decode(#[from] ApplicationError),
    /// The worker recorded a failure.
    #[error("managed run failed: {0}")]
    Failed(String),
    /// The worker recorded a cancellation.
    #[error("managed run cancelled: {0}")]
    Cancelled(String),
    /// A successful run is missing its persisted answer.
    #[error("managed run has no stored output")]
    MissingOutput,
}

impl<O: Send + Sync + 'static> AgentApplication<O> {
    /// Read the authorized journal once. Returns None for unfinished runs,
    /// including paused runs. Use the application matching the run definition.
    /// Redacted or truncated journal output may fail typed decoding.
    pub async fn managed_output(
        &self,
        service: &RunService,
        id: &str,
        who: Option<&AuthPrincipal>,
    ) -> Result<Option<O>, ManagedOutputError> {
        let events = service.events_as(id, who).await?;
        for entry in events.into_iter().rev() {
            match entry.event {
                RunEventKind::RunFinished { output, .. } => {
                    return Ok(Some(self.decode_output(&output)?))
                }
                RunEventKind::RunFailed { error } => return Err(ManagedOutputError::Failed(error)),
                RunEventKind::RunCancelled { reason } => {
                    return Err(ManagedOutputError::Cancelled(reason))
                }
                _ => {}
            }
        }
        Ok(None)
    }

    /// Read an authorized PostgreSQL result with the same semantics as
    /// [Self::managed_output]. The server may redact the stored output.
    #[cfg(feature = "managed-postgres")]
    pub async fn postgres_output(
        &self,
        service: &crate::managed::postgres::PostgresService,
        id: &str,
        who: &AuthPrincipal,
    ) -> Result<Option<O>, ManagedOutputError> {
        use crate::managed::postgres::Phase;
        let view = service.view(who, id).await?;
        match view.phase {
            Phase::Succeeded => Ok(Some(
                self.decode_output(&view.outcome.ok_or(ManagedOutputError::MissingOutput)?)?,
            )),
            Phase::Failed => Err(ManagedOutputError::Failed(view.outcome.unwrap_or_default())),
            Phase::Cancelled => Err(ManagedOutputError::Cancelled(
                view.outcome.unwrap_or_default(),
            )),
            Phase::Queued | Phase::Leased | Phase::Waiting => Ok(None),
        }
    }
}
