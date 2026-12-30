# AG-UI wire check

The loopback demo runs deterministic managed tasks. No API credentials or model calls are needed.

Start the demo.

```sh
cargo run --locked -p lc-runtime --features managed --example managed_http_demo
```

Install `@ag-ui/core@1.0.9` and `zod@4` into an external test directory. Run the client with the loopback URL printed by the demo and the absolute path to `@ag-ui/core/dist/schemas.mjs` from that installation.

```sh
node crates/lc-runtime/tests/official_sdk/ag_ui_client.mjs http://127.0.0.1:8000 /path/to/node_modules/@ag-ui/core/dist/schemas.mjs
```

The client validates the initial managed snapshot, disconnects, posts a revision and an answer, reconnects from the snapshot cursor, and validates the observed control revision and completion projection. This is a subscription for previously submitted runs. Start and control requests use the runtime HTTP API.

## MCP Tasks input and worker recovery

Use Node.js 20 or newer and install the official TypeScript MCP server SDK and
Zod in an external directory. Set `MCP_TASKS_SDK_HOME` to that directory before
running this integration test.

```sh
npm install --prefix /path/to/sdk @modelcontextprotocol/server@2.6.0 zod@4
MCP_TASKS_SDK_HOME=/path/to/sdk cargo test --locked -p lc-runtime --features managed --test mcp_tasks_official_sdk -- --ignored
```

The test starts the SDK's real Tasks extension over loopback HTTP, waits for
its elicitation request, reopens the LangChainRust runtime from the same
SQLite and binding directories, and forwards an answer. It verifies the
result and checks the SDK observed one tool start and one input response.
The independent SDK server stays alive during the LangChainRust worker
restart. Its test task store is in memory.
