#![warn(missing_docs)]
// lc-tools/src/lib.rs
//! Built-in tools for langchainrust.
//!
//! Provides a collection of ready-to-use tools for agents:
//! - `Calculator`: Math expression evaluation
//! - `DateTimeTool`: Date/time queries and calculations
//! - `SimpleMathTool`: Advanced math operations
//! - `PythonREPLTool`: Python code execution (disabled by default)
//! - `DuckDuckGoSearchTool`: Web search via DuckDuckGo
//! - `HostedSearchTool`: hosted search backends (Tavily / Serper / Exa), see [`hosted_search`]
//! - `URLFetchTool`: Web page fetching and parsing
//! - `WikipediaTool`: Wikipedia search
//! - `FileTool`: Sandboxed file operations
//! - `HTTPTool`: HTTP requests with SSRF protection
//! - `SQLTool`: Read-only SQL queries (feature-gated)
//! - `ComputerUseTool`: Screen interaction via Anthropic API
//! - `SandboxTool` / `LocalSandbox`: Code execution sandbox

#[cfg(feature = "browser-cdp")]
pub mod browser;
mod calculator;
pub mod connectors;
mod datetime;
pub mod email_tool;
/// 0.37.0: replaceable execution environments and session records.
pub mod execution_env;
mod expr_eval;
pub mod extended;
pub mod hosted_search;
mod math;
mod python_filter;
mod python_repl;
/// 0.37.0: remote Skills over MCP (draft contract; enable `remote-skills`).
#[cfg(feature = "remote-skills")]
pub mod remote_skills;
pub mod s3_write;
pub mod saas;
pub mod sandbox;
pub mod schema;
mod search;
#[cfg(feature = "remote-skills")]
pub mod skill_catalog;
mod skills;
mod ssrf;
mod url_fetch;
pub mod webhooks;
mod wikipedia;

pub use calculator::{Calculator, CalculatorInput, CalculatorOutput};
pub use connectors::{
    gcs_object_url, GcsGetInput, GcsGetTool, GitFileEntry, GitFilesInput, GitFilesOutput,
    GitFilesTool, ObjectOutput, S3GetInput, S3GetTool,
};
pub use datetime::{DateTimeInput, DateTimeOutput, DateTimeTool};
pub use email_tool::{
    parse_email, split_mbox, EmailMessage, EmailTool, EmailToolInput, EmailToolOutput,
};
pub use execution_env::{
    CommandOutput, EnvironmentCapabilities, EnvironmentCommand, EnvironmentError,
    EnvironmentHandle, EnvironmentManager, EnvironmentRequirements, EnvironmentSession,
    EnvironmentSessionStore, EnvironmentSpec, EnvironmentState, EnvironmentStatus,
    ExecutionEnvironment, FileEnvironmentSessionStore, HttpRemoteEnvironmentTransport,
    LocalExecutionEnvironment, MemoryEnvironmentSessionStore, MigrationCheck, RemoteEnvironment,
    RemoteEnvironmentTransport, RemoteExecutionEnvironment, SessionEvent, SessionEventKind,
    SessionState, WorkspaceManifest,
};
pub use extended::computer::ScreenBackend;
pub use extended::{
    ComputerMode, ComputerUseInput, ComputerUseOutput, ComputerUseTool, FileTool, HTTPTool,
};
pub use hosted_search::HostedSearchTool;
pub use math::{MathInput, MathOutput, SimpleMathTool};
pub use python_repl::{PythonREPLInput, PythonREPLOutput, PythonREPLTool};
#[cfg(feature = "remote-skills")]
pub use remote_skills::{
    verify_script_environment, RemoteResourcePayload, RemoteSkill, RemoteSkillClient,
    RemoteSkillError, RemoteSkillManifest, RemoteSkillResource, RemoteSkillSource,
    RemoteSkillTransport, StatelessMcpSkillTransport, MAX_REMOTE_SKILL_BODY_BYTES,
    MAX_REMOTE_SKILL_MANIFEST_ENTRIES, MAX_REMOTE_SKILL_RESOURCES, MAX_REMOTE_SKILL_RESOURCE_BYTES,
    MAX_REMOTE_SKILL_RESPONSE_BYTES, SKILLS_OVER_MCP_DRAFT_VERSION,
};
pub use s3_write::{
    gcs_upload_url, sign_v4, GcsPutInput, GcsPutTool, S3PutInput, S3PutTool, SigV4Request,
};
pub use saas::{
    parse_confluence_content, parse_notion_blocks, ConfluencePageInput, ConfluencePageTool,
    NotionPageInput, NotionPageTool,
};
pub use sandbox::{CodeSandbox, Language, LocalSandbox, RunResult, SandboxError, SandboxTool};
pub use schema::{parameters_from_schema, tool_parameters};
pub use search::{DuckDuckGoSearchTool, SearchInput, SearchOutput};
pub use skills::{
    Skill, SkillBundleEntry, SkillError, SkillExecutionApproval, SkillFrontmatter,
    SkillPermissions, MAX_BUNDLE_ENTRIES, MAX_RESOURCE_BYTES, MAX_SKILL_MD_BYTES,
};
pub use url_fetch::{URLFetchInput, URLFetchOutput, URLFetchTool};
pub use webhooks::{DiscordWebhookInput, DiscordWebhookTool, SlackWebhookInput, SlackWebhookTool};
pub use wikipedia::{WikipediaInput, WikipediaOutput, WikipediaTool};

// Re-export core tool types for convenience
pub use lc_core::tools::{BaseTool, Tool, ToolError};

// Re-export #[tool] procedural macro
pub use lc_tools_derive::tool;
