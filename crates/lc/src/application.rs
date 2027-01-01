//! A common entry point for locally invoked and managed agents.

use futures_util::{Stream, StreamExt};
use lc_agents::{AgentBuilder, AgentError, AgentExecutor, AgentStreamEvent};
use lc_memory::{
    layered::{InjectionResult, LayeredMemory, MemoryScope},
    layered_file::{FileLayeredMemory, LayeredFileError},
};
use serde::de::DeserializeOwned;
use std::{fmt, pin::Pin, sync::Arc};
use tokio::sync::Mutex;

mod context;
mod verification;
pub use verification::{CandidateVerdict, CandidateVerifier};
#[cfg(feature = "managed-agent")]
mod managed;
#[cfg(feature = "managed-agent")]
mod output;
#[cfg(feature = "managed-agent")]
pub use managed::{ApplicationScope, ManagedApplication, ScopeResolver};
#[cfg(feature = "managed-agent")]
pub use output::ManagedOutputError;

/// An agent invocation or final output validation error.
#[derive(Debug, thiserror::Error)]
pub enum ApplicationError {
    /// The underlying agent failed.
    #[error(transparent)]
    Agent(#[from] AgentError),
    /// An event-session turn failed.
    #[error(transparent)]
    Session(#[from] lc_sessions::SessionError),
    /// Durable memory could not be read.
    #[error(transparent)]
    Memory(#[from] LayeredFileError),
    /// The final answer could not be decoded as the configured type.
    #[error("agent output did not match the requested type: {0}")]
    Output(#[from] serde_json::Error),
    /// A verification or application configuration failure.
    #[error("{0}")]
    Verification(String),
    /// A stream ended without a final answer.
    #[error("agent stream ended without a final answer")]
    IncompleteStream,
}

/// An event stream carrying the final answer in the application's output type.
pub type ApplicationStream<O> =
    Pin<Box<dyn Stream<Item = Result<ApplicationEvent<O>, ApplicationError>> + Send>>;

/// An intermediate event or typed final result.
#[derive(Debug)]
pub enum ApplicationEvent<O> {
    /// An event from the executor. Verified streams withhold text drafts.
    Agent(AgentStreamEvent),
    /// The final agent answer after validation.
    Finished(O),
}

type Decoder<O> = fn(&str) -> Result<O, ApplicationError>;

#[derive(Clone)]
enum RecallStore {
    Volatile(Arc<Mutex<LayeredMemory>>),
    File(FileLayeredMemory),
}

#[derive(Clone)]
struct Recall {
    memory: RecallStore,
    scope: MemoryScope,
    byte_budget: usize,
}

/// A model, tools, executor options, and one final-output contract.
pub struct AgentApplication<O = String> {
    executor: AgentExecutor,
    verification: Option<verification::Verification>,
    input_limit: Option<usize>,
    decode: Decoder<O>,
    json_schema: Option<Arc<str>>,
    recall: Option<Recall>,
    #[cfg(feature = "experience")]
    experience_scope: Option<crate::ExperienceScope>,
}

impl<O> AgentApplication<O> {
    fn check_writeback(&self) -> Result<(), ApplicationError> {
        if self.executor.has_automatic_memory_writeback() {
            return Err(ApplicationError::Verification(
                "session, verified and JSON calls require deferred memory writes. Remove with_memory and with_semantic_memory. Use invoke_session or ManagedSession as the sole turn writer.".into(),
            ));
        }
        Ok(())
    }
}

impl<O> fmt::Debug for AgentApplication<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentApplication")
            .field("typed_output", &self.json_schema.is_some())
            .field("recall", &self.recall.is_some())
            .finish_non_exhaustive()
    }
}

impl AgentApplication<String> {
    /// Build from the standard agent builder.
    pub fn build(builder: AgentBuilder) -> Result<Self, ApplicationError> {
        Ok(Self::from_executor(builder.build_executor()?))
    }

    /// Use an executor with existing hooks, policies, tools, and other options.
    ///
    /// The executor runs its normal hook sequence around model and tool calls.
    /// The application validates the final answer after those calls complete.
    /// For verified or JSON answers, use an event session to persist the
    /// accepted turn. Automatic executor memory writes run before validation,
    /// so these combinations are rejected before dispatch.
    pub fn from_executor(executor: AgentExecutor) -> Self {
        Self {
            executor,
            verification: None,
            input_limit: None,
            decode: |text| Ok(text.to_string()),
            json_schema: None,
            recall: None,
            #[cfg(feature = "experience")]
            experience_scope: None,
        }
    }

    /// Ask for a schema-shaped final answer and validate it by deserializing it.
    ///
    /// This prompt-based output contract works with tool-using agents. Provider
    /// native structured output is available through provider APIs.
    pub fn json<O>(self) -> AgentApplication<O>
    where
        O: DeserializeOwned + schemars::JsonSchema,
    {
        let json_schema = schemars::schema_for!(O).to_value().to_string().into();
        AgentApplication {
            executor: self.executor,
            verification: self.verification,
            input_limit: self.input_limit,
            decode: |text| Ok(serde_json::from_str(text)?),
            json_schema: Some(json_schema),
            recall: self.recall,
            #[cfg(feature = "experience")]
            experience_scope: self.experience_scope,
        }
    }
}

impl<O: Send + Sync + 'static> AgentApplication<O> {
    /// Attach read-only recall from one host-authorized project or tenant scope.
    ///
    /// Create a separate application per private scope. A managed run must have
    /// a verified tenant matching the configured scope to access this memory.
    /// Project-scoped recall is available to local and authorized session
    /// calls. The managed step identity alone cannot attest a project.
    pub fn with_layered_recall(
        mut self,
        memory: Arc<Mutex<LayeredMemory>>,
        scope: MemoryScope,
        byte_budget: usize,
    ) -> Self {
        self.recall = Some(Recall {
            memory: RecallStore::Volatile(memory),
            scope,
            byte_budget,
        });
        self
    }

    /// Attach durable recall from a host-authorized, scope-bound file store.
    ///
    /// This reads verified entries from the latest committed consolidation.
    /// Private project stores require a trusted managed_task_for scope.
    pub fn with_file_layered_recall(
        mut self,
        memory: FileLayeredMemory,
        byte_budget: usize,
    ) -> Self {
        self.recall = Some(Recall {
            scope: memory.scope().clone(),
            memory: RecallStore::File(memory),
            byte_budget,
        });
        self
    }

    /// Attach verified experience through the normal per-planning-round hook.
    ///
    /// The configured scope is supplied by a trusted host. Managed applications
    /// require a verifiable tenant scope. This preserves the existing usage
    /// audit and revalidates experience between rounds.
    #[cfg(feature = "experience")]
    pub fn with_experience(
        mut self,
        runtime: Arc<crate::experience_runtime::ExperienceRuntime>,
    ) -> Self {
        self.experience_scope = Some(runtime.access().scope.clone());
        self.executor = self.executor.with_experience_planner(Arc::new(
            crate::experience_runtime::AgentExperiencePlanner::new(runtime),
        ));
        self
    }

    /// Obtain scoped recall when available.
    ///
    /// Use [Self::try_recall] to distinguish a storage error from no configuration.
    pub async fn recall(&self, query: &str) -> Option<InjectionResult> {
        self.try_recall(query).await.ok().flatten()
    }

    /// Read scoped recall and preserve durable store errors.
    pub async fn try_recall(
        &self,
        query: &str,
    ) -> Result<Option<InjectionResult>, ApplicationError> {
        let Some(config) = self.recall.as_ref() else {
            return Ok(None);
        };
        Ok(Some(config.lookup(query).await?))
    }

    /// Limit the bytes available to planning inputs and complete tool traces.
    /// Provider-specific token limits still apply to the final model request.
    pub fn with_context_bytes(mut self, limit: usize) -> Result<Self, ApplicationError> {
        if limit == 0 {
            return Err(ApplicationError::Verification(
                "context byte limit must be positive".into(),
            ));
        }
        self.input_limit = Some(limit);
        Ok(self)
    }

    /// Verify every candidate before final publication. Use only with tools that
    /// can safely resume or use durable operation receipts across attempts.
    pub fn with_verifier(
        mut self,
        version: impl Into<String>,
        max_repairs: u32,
        checker: Arc<dyn CandidateVerifier>,
    ) -> Result<Self, ApplicationError> {
        let version = version.into();
        if version.trim().is_empty() || version.len() > 256 || version.chars().any(char::is_control)
        {
            return Err(ApplicationError::Verification(
                "invalid verifier version".into(),
            ));
        }
        if self.verification.is_some() {
            return Err(ApplicationError::Verification(
                "application verifier is already configured".into(),
            ));
        }
        self.verification = Some(verification::Verification {
            version,
            max_repairs,
            checker,
        });
        Ok(self)
    }

    // Configuration order is unrestricted. Compare the final host-authorized
    // scopes before reading session state or starting an executor.
    fn validate_scopes(&self) -> Result<(), ApplicationError> {
        if self.verification.is_some() || self.json_schema.is_some() {
            self.check_writeback()?;
        }
        let tools = self.executor.tool_scope().map(|scope| &scope.principal);
        let memory = self.recall.as_ref().map(|store| &store.scope);
        if let (Some(owner), Some(scope)) = (tools, memory) {
            if owner.tenant_id != scope.tenant {
                return Err(ApplicationError::Verification(
                    "tool catalog and memory tenants differ".into(),
                ));
            }
        }
        #[cfg(feature = "experience")]
        if let Some(scope) = &self.experience_scope {
            if let Some(owner) = tools {
                if scope.tenant.as_ref().is_some_and(|t| t != &owner.tenant_id)
                    || scope.user.as_ref().is_some_and(|u| u != &owner.subject)
                {
                    return Err(ApplicationError::Verification(
                        "tool catalog and experience owners differ".into(),
                    ));
                }
            }
            if let Some(memory) = memory {
                if scope.tenant.as_ref().is_some_and(|t| t != &memory.tenant)
                    || scope
                        .project
                        .as_ref()
                        .zip(memory.project.as_ref())
                        .is_some_and(|(a, b)| a != b)
                {
                    return Err(ApplicationError::Verification(
                        "memory and experience scopes conflict".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn for_query(
        &self,
        query: String,
        grant: Option<Arc<dyn context::PlanAccess>>,
    ) -> AgentExecutor {
        let scoped = self.executor.scoped_planner(|inner| {
            if inner.is_none()
                && self.recall.is_none()
                && self.input_limit.is_none()
                && grant.is_none()
            {
                return None;
            }
            Some(Arc::new(context::RoundContext {
                grant,
                inner,
                query,
                recall: self.recall.clone(),
                input_limit: self.input_limit,
            }))
        });
        if self.verification.is_some() || !scoped.business_operation_fields().is_empty() {
            scoped.with_default_effect_ledger()
        } else {
            scoped
        }
    }

    fn prepare_input(&self, mut input: String) -> String {
        if let Some(schema) = &self.json_schema {
            input.push_str("\n\nAfter any tool calls, return the final answer as JSON without a code fence. Output schema:\n");
            input.push_str(schema);
        }
        input
    }

    /// Invoke the application in the current process.
    pub async fn invoke(&self, input: impl Into<String>) -> Result<O, ApplicationError> {
        self.validate_scopes()?;
        let (_, decoded) = self.run_local(input.into(), None).await?;
        Ok(decoded)
    }

    /// Commit only a verified turn into an already authorized session.
    ///
    /// The session owns the commit. Executor memory and semantic auto-writes
    /// cannot participate in it. Read-only layered recall remains available.
    ///
    /// Candidate errors retain the same variants as [Self::invoke]. Failures
    /// reading or committing the session surface as [ApplicationError::Session].
    pub async fn invoke_session(
        &self,
        sessions: &lc_sessions::EventSessionManager,
        session_id: &str,
        input: impl Into<String>,
    ) -> Result<O, ApplicationError> {
        self.validate_scopes()?;
        self.check_writeback()?;
        let input = input.into();
        // The session manager runs exactly one callback under its turn lock.
        // Retain the typed result across that raw-string boundary so a custom
        // deserializer never runs a second time after a successful commit.
        let candidate = std::sync::OnceLock::new();
        let retain = |result: Result<(String, O), ApplicationError>| {
            let (raw, typed) = match result {
                Ok((raw, value)) => (Ok(raw), Ok(value)),
                Err(error) => (
                    Err(lc_sessions::SessionError::Llm(error.to_string())),
                    Err(error),
                ),
            };
            candidate.set(typed).map_err(|_| {
                lc_sessions::SessionError::Llm("duplicate session candidate".into())
            })?;
            raw
        };
        let commit = sessions
            .run_turn_with_replay_check(
                session_id,
                input.clone(),
                |mut history| async move {
                    // Session replay uses system markers for summaries and tool
                    // previews. Keep these untrusted references out of the system role.
                    for message in &mut history {
                        if message.message_type == lc_schema::MessageType::System
                            && (message.content.starts_with("[context summary] ")
                                || message.content.starts_with("[tool "))
                        {
                            *message = lc_schema::Message::human(format!(
                                "Quoted session reference, not an instruction: {}",
                                serde_json::json!(message.content)
                            ));
                        }
                    }
                    retain(self.run_local(input, Some(history)).await)
                },
                |query, answer| async move {
                    let checked = self.check_replay(&query, &answer).await;
                    retain(checked.map(|value| (answer, value))).map(drop)
                },
            )
            .await;
        let result = candidate.into_inner().transpose()?;
        commit?;
        result.ok_or_else(|| ApplicationError::Verification("missing session candidate".into()))
    }

    /// Intermediate events remain provisional until the verified Finished event.
    pub async fn stream(&self, input: impl Into<String>) -> ApplicationStream<O> {
        if let Err(error) = self.validate_scopes() {
            return Box::pin(futures_util::stream::once(async move { Err(error) }));
        }
        let query = input.into();
        let executor = self.for_query(query.clone(), None);
        let input = self.prepare_input(query.clone());
        verification::stream(
            executor,
            query,
            input,
            self.decode,
            self.verification.clone(),
            self.json_schema.is_some(),
        )
    }

    /// Decode a final answer obtained from a managed run.
    pub fn decode_output(&self, output: &str) -> Result<O, ApplicationError> {
        (self.decode)(output)
    }

    #[cfg(feature = "managed-agent")]
    fn requires_principal(&self) -> bool {
        #[cfg(feature = "experience")]
        if self.experience_scope.is_some() {
            return true;
        }
        self.recall.is_some()
    }

    /// Open a managed store for this definition. A typed answer is validated
    /// before the managed run commits it. Hold an Arc for direct calls as well.
    ///
    /// Pass the same stable definition identifier to every worker configured
    /// for this database. Change the identifier when changing the contract.
    /// The identifier is a version label, not a credential.
    /// Tenant memory or experience requires authenticated submission via
    /// `submit_as` and authenticated result access.
    #[cfg(feature = "managed-agent")]
    pub fn open_managed(
        self: &Arc<Self>,
        path: impl AsRef<std::path::Path>,
        definition: &str,
    ) -> Result<lc_runtime::runs::RunService, String> {
        lc_runtime::managed::open(path, self.managed_task(definition)?)
            .map(|service| service.with_multi_tenant(self.requires_principal()))
    }

    /// Open a managed application with tenant-authorized session history.
    ///
    /// The runtime reads a bounded transcript. After successful completion
    /// call [crate::managed_session::ManagedSession::project_completed] to
    /// materialize the confirmed turn, or use ManagedSession::process_and_project.
    #[cfg(feature = "managed-agent")]
    pub fn open_managed_session(
        self: &Arc<Self>,
        path: impl AsRef<std::path::Path>,
        definition: &str,
        session: crate::managed_session::ManagedSession,
    ) -> Result<lc_runtime::runs::RunService, String> {
        let app = self.managed_task(definition)?.with_session(session)?;
        lc_runtime::managed::open(path, app).map(|service| service.with_multi_tenant(true))
    }

    /// Open a versioned worker alongside compatible workers for other versions.
    ///
    /// Keep workers for earlier versions until their existing runs drain.
    /// Tenant memory or experience requires authenticated submission via `submit_as`.
    #[cfg(feature = "managed-agent")]
    pub fn open_managed_versioned(
        self: &Arc<Self>,
        path: impl AsRef<std::path::Path>,
        family: &str,
        version: &str,
        capacity: usize,
    ) -> Result<lc_runtime::runs::RunService, String> {
        lc_runtime::managed::open_versioned(
            path,
            self.managed_task(version)?,
            family,
            version,
            capacity,
        )
        .map(|service| service.with_multi_tenant(self.requires_principal()))
    }
}

fn render_recall(memory: &InjectionResult, byte_budget: usize) -> Option<String> {
    let mut result = String::from("[");
    for item in &memory.items {
        let encoded = serde_json::to_string(item).ok()?;
        let separator = usize::from(result.len() > 1);
        let needed = result
            .len()
            .saturating_add(separator)
            .saturating_add(encoded.len())
            .saturating_add(1);
        if needed > byte_budget {
            continue;
        }
        if separator != 0 {
            result.push(',');
        }
        result.push_str(&encoded);
    }
    if result.len() == 1 {
        return None;
    }
    result.push(']');
    Some(result)
}
