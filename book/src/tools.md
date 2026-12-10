# Tools

LangChainRust ships with 12+ built-in tools and a `#[tool]` macro for custom tools.

## Built-in Tools

| Tool | Struct | Name | Key Input |
|------|--------|------|-----------|
| Calculator | `Calculator` | `calculator` | `expression: String` |
| DateTime | `DateTimeTool` | `datetime` | `operation`, `datetime`, `unit` |
| Math | `SimpleMathTool` | `math` | `operation`, `value`, `value2` |
| Python REPL | `PythonREPLTool` | `python_repl` | `code: String` |
| DuckDuckGo Search | `DuckDuckGoSearchTool` | `web_search` | `query: String` |
| URL Fetch | `URLFetchTool` | `url_fetch` | `url`, `operation` |
| Wikipedia | `WikipediaTool` | `wikipedia` | `query`, `lang` |
| File | `FileTool` | `file_operation` | `op`, `path`, `content` |
| HTTP | `HTTPTool` | `http_request` | `url`, `method`, `body` |
| SQL | `SQLTool` | `sql_query` | SQL string |
| Computer Use | `ComputerUseTool` | `computer_use` | `action`, `coordinate` |
| Email | `EmailTool` | `email_read` | `path` (`.eml` / `.mbox`) |
| Sandbox | `SandboxTool<S>` | `code_interpreter` | `code: String` |
| S3 object (read) | `S3GetTool` | `s3_get` | `url` (public/presigned) |
| S3 object (write) | `S3PutTool` | `s3_put` | `bucket`, `key`, `body` (SigV4) |
| GCS object (write) | `GcsPutTool` | `gcs_put` | `bucket`, `object`, `body` |
| Slack webhook | `SlackWebhookTool` | `slack_webhook` | `text` |
| Discord webhook | `DiscordWebhookTool` | `discord_webhook` | `content` |
| Notion page | `NotionPageTool` | `notion_page` | `page_id` |
| Confluence page | `ConfluencePageTool` | `confluence_page` | `content_id` |
| GCS object (read) | `GcsGetTool` | `gcs_get` | `bucket`, `object` |
| Git working tree | `GitFilesTool` | `git_files` | `path`, `extensions` |
| CDP browser (feature `browser-cdp`) | `CdpBrowserTool` | `browser_cdp` | `operation`, `url`, `selector`, `text`, `key` |

### Browser actions

The CDP tool supports `navigate`, `extract_text`, `extract_links`, `metadata`,
`click`, `type`, `key_press`, `screenshot`, `wait_for`, and `close`.
`ChromeLauncher` starts a local headless Chrome with a temporary profile and a
free debugger port, then `ChromeSession::close` kills it and removes the profile:

```rust
use langchainrust::{BrowserInput, CdpBrowserTool, ChromeLauncher};

let session = ChromeLauncher::find().unwrap().with_headless(true).launch().await?;
let tool = CdpBrowserTool::connect(session.debugger_url()).await?;
tool.invoke(BrowserInput { operation: "click".into(), selector: Some("#go".into()), ..Default::default() }).await?;
session.close().await?;
```

The debugger probe bypasses system proxies (`.no_proxy()`): a proxy answering
502 for loopback would otherwise look like a broken CDP endpoint.

## Using Tools with Agents

```rust
use langchainrust::tools::{Calculator, DateTimeTool, SimpleMathTool};
use langchainrust::{FunctionCallingAgent, AgentExecutor, BaseAgent};
use std::sync::Arc;

let tools: Vec<Arc<dyn BaseTool>> = vec![
    Arc::new(Calculator::new()),
    Arc::new(DateTimeTool::new()),
    Arc::new(SimpleMathTool::new()),
];

let agent = FunctionCallingAgent::new(llm, tools.clone(), None);
let executor = AgentExecutor::new(Arc::new(agent) as Arc<dyn BaseAgent>, tools)
    .with_max_iterations(5);

let result = executor.invoke("Calculate 15 * 4 and tell me the time".to_string()).await?;
```

## Security Features

**HTTPTool**: SSRF protection by default -- blocks private IPs (127.0.0.1, 10.x, 192.168.x, cloud metadata).

**FileTool**: Path traversal prevention, extension whitelist, size limits.

**SQLTool**: SELECT-only, blocks SQL comments and dangerous patterns (sleep, benchmark, exec).

**PythonREPLTool**: Disabled by default; blocks dangerous imports (os, subprocess, socket); configurable timeout.

## Sandbox

```rust
use langchainrust::tools::sandbox::{LocalSandbox, CodeSandbox, Language, SandboxTool};

let sandbox = LocalSandbox::new();
let result = sandbox.run("print(2 + 2)", Language::Python, 10_000).await?;
// result.stdout, result.stderr, result.exit_code

let tool = SandboxTool::new(LocalSandbox::new(), Language::Python).with_timeout(10_000);
```

## Computer Use

`ComputerUseTool::new_with_backend(w, h, Arc<dyn ScreenBackend>)` injects a mock
or remote screen backend. The default `NativeScreenBackend` drives the real
desktop (feature `computer-native`); a recording backend makes action-sequence
tests deterministic without touching a display.



```rust
use langchainrust::tools::ComputerUseTool;

let tool = ComputerUseTool::new_anthropic("sk-...", 1920, 1080);
// Actions: screenshot, click, type, scroll, key_press, wait
```

## See also

- [Tool macro](tool-macro.md) — derive a typed tool in one attribute
- [Full usage guide](https://github.com/atliliw/langchainrust/blob/main/docs/USAGE_EN.md)

## Tool catalog

### Core

| Tool | Notes |
|---|---|
| `Calculator` | Arithmetic expressions |
| `SimpleMathTool` | Powers, roots, trig, constants |
| `DateTimeTool` | Current time, arithmetic, formatting |
| `PythonREPLTool` | Python execution; **disabled by default** |
| `DuckDuckGoSearchTool` | Keyless web search |
| `WikipediaTool` | Wikipedia search + summary |
| `URLFetchTool` | Fetch a page through the SSRF guard |
| `FileTool::new(base_path)` | Read/write inside a base directory |
| `HTTPTool::new()` | HTTP requests with SSRF protection |
| `SQLTool::new(path)` | Read-only SQLite queries (feature-gated) |
| `ComputerUseTool` | Screen interaction (Anthropic API or native) |
| `SandboxTool` | Code execution (see [Security](./security.md)) |

### Hosted search

`HostedSearchTool` wraps a `SearchBackend` (Tavily / Serper / Exa):

```rust
use langchainrust::tools::HostedSearchTool;

let search = HostedSearchTool::new(tavily_backend);
```

Prefer a hosted backend when you need result quality or rate limits beyond
DuckDuckGo.

### Object stores and SaaS

| Tool | Constructor |
|---|---|
| `S3GetTool` | unit struct — public/presigned URL |
| `S3PutTool` | `S3PutTool::new()` — SigV4 signing |
| `GcsGetTool` | unit struct |
| `GcsPutTool` | unit struct — media upload |
| `GitFilesTool` | reads a local working tree |
| `EmailTool` | unit struct — EML/MBOX parsing |
| `NotionPageTool` | `NotionPageTool::new(token)` |
| `ConfluencePageTool` | `ConfluencePageTool::new(base_url, auth_header)` |
| `SlackWebhookTool` | `SlackWebhookTool::new(url)` |
| `DiscordWebhookTool` | `DiscordWebhookTool::new(url)` |

All network access goes through `lc_core::ssrf`, so a model-supplied URL cannot
reach private ranges. Webhook URLs are bound at construction, never taken from
model output.

### Browser automation

Feature `browser-cdp`:

```toml
langchainrust = { version = "0.34", features = ["browser-cdp"] }
```

| Type | Use |
|---|---|
| `CdpBrowser` | Connect to a CDP endpoint |
| `ChromeLauncher` / `ChromeSession` | Start/stop a local headless Chrome |

Actions: navigate, extract, click, type, press key, screenshot, wait for a
condition, close. Loopback CDP clients bypass system proxies automatically.

### Skills

`Skill` / `SkillFrontmatter` load `SKILL.md`-style capability documents (name,
description, version, body) for discovery and prompt injection. The same shape
is what MCP `skills/list` / `skills/get` serves.

## Writing a tool

Implement `BaseTool` (or use the [`tool` macro](tool-macro.md)). Keep the input
schema strict and the output textual — the agent sees the description and the
JSON schema, nothing else.

Security rules for new tools:

1. Validate every path against a base directory.
2. Route every URL through `lc_core::ssrf`.
3. Bound response sizes and execution time.
4. Never interpolate model output into a shell command.
5. Return errors as data (`Err(ToolError::...)`), not panics.
