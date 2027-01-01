//! Ordered asynchronous admission with cancellation-safe, per-call cleanup.
use super::{AgentError, AgentExecutor};
use async_trait::async_trait;
use lc_core::Principal;
use std::sync::Arc;

/// Metadata from a trusted executor. Input is untrusted user data.
pub struct MiddlewareContext<'a> {
    /// Original user input.
    pub input: &'a str,
    /// Host-assigned identity, when configured.
    pub principal: Option<&'a Principal>,
    /// Whether the consumer requested a stream.
    pub streaming: bool,
}

/// Outcome observed by the per-call cleanup callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MiddlewareExit {
    /// Executor returned its final answer.
    Completed,
    /// A later middleware refused admission.
    Rejected,
    /// Execution failed.
    Failed,
    /// The invocation future or stream was abandoned.
    Cancelled,
}

/// A single per-invocation release action. Keep this callback synchronous and
/// non-blocking so it can run on cancellation without a surviving runtime.
pub type MiddlewareRelease = Box<dyn FnOnce(MiddlewareExit) + Send + Sync>;

/// Extensions enter in registration order. Names must be unique and include
/// a version when the extension affects a durable execution contract.
#[async_trait]
pub trait AgentMiddleware: Send + Sync {
    /// Stable extension identifier.
    fn id(&self) -> &str;
    /// These extensions must already have entered when this one starts.
    fn requires(&self) -> &[&str] {
        &[]
    }
    /// Mutually exclusive extensions.
    fn conflicts(&self) -> &[&str] {
        &[]
    }
    /// Reject with an error or return a release action bound to this call.
    /// Protect resources acquired before returning with local RAII guards.
    async fn enter(&self, ctx: &MiddlewareContext<'_>) -> Result<MiddlewareRelease, AgentError>;
}

#[derive(Default)]
pub(super) struct ActiveMiddleware {
    release: Vec<MiddlewareRelease>,
}

impl ActiveMiddleware {
    #[cfg(test)]
    pub(super) fn for_test(release: MiddlewareRelease) -> Self {
        Self {
            release: vec![release],
        }
    }

    pub(super) fn finish(&mut self, outcome: MiddlewareExit) {
        while let Some(release) = self.release.pop() {
            release(outcome);
        }
    }
}

impl Drop for ActiveMiddleware {
    fn drop(&mut self) {
        self.finish(MiddlewareExit::Cancelled);
    }
}

impl AgentExecutor {
    /// Append extensions to direct and streamed calls, including managed
    /// calls that use this executor. Dependencies must precede their users.
    pub fn with_middleware(
        mut self,
        extensions: Vec<Arc<dyn AgentMiddleware>>,
    ) -> Result<Self, AgentError> {
        self.middleware.extend(extensions);
        let ids = self.middleware_ids();
        for (index, extension) in self.middleware.iter().enumerate() {
            let id = &ids[index];
            if id.trim().is_empty() || ids[..index].contains(id) {
                return Err(AgentError::Other(format!(
                    "empty or duplicate middleware ID: {id}"
                )));
            }
            for dependency in extension.requires() {
                if !ids[..index].iter().any(|name| name == *dependency) {
                    return Err(AgentError::Other(format!(
                        "middleware {id} requires {dependency} before it"
                    )));
                }
            }
            for conflict in extension.conflicts() {
                if ids.iter().any(|name| name == *conflict) {
                    return Err(AgentError::Other(format!(
                        "middleware {id} conflicts with {conflict}"
                    )));
                }
            }
        }
        Ok(self)
    }

    /// Stable registration order for managed definition fingerprints.
    pub fn middleware_ids(&self) -> Vec<String> {
        self.middleware
            .iter()
            .map(|layer| layer.id().to_owned())
            .collect()
    }

    pub(super) async fn enter_middleware(
        &self,
        input: &str,
        streaming: bool,
    ) -> Result<ActiveMiddleware, AgentError> {
        let ctx = MiddlewareContext {
            input,
            principal: self.governance_principal.as_ref(),
            streaming,
        };
        let mut active = ActiveMiddleware::default();
        for extension in &self.middleware {
            match extension.enter(&ctx).await {
                Ok(release) => active.release.push(release),
                Err(error) => {
                    active.finish(MiddlewareExit::Rejected);
                    return Err(error);
                }
            }
        }
        Ok(active)
    }
}
