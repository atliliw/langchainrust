# ACP v1 adapter for an existing managed runtime

This stdio adapter uses the official ACP SDK v2.16.1 in its v1 protocol mode. Point it at a loopback LangChainRust runtime that a trusted host has configured with a fixed workspace and worker. The bridge starts no commands or client-supplied MCP servers. Each ACP connection scopes its own text conversation history. Close and reopen the runtime independently to retain durable run data. This adapter does not advertise ACP session loading or remote filesystem capabilities.

1. Start the reference runtime with `cargo run --locked -p lc-runtime --features managed --example managed_http_demo`.
2. Install `@agentclientprotocol/sdk@2.16.1` into a separate test directory.
3. Launch `node bridge.mjs LOOPBACK_URL WORKSPACE FILE_URL_TO_SDK` as the editor's ACP command. Set `LC_ACP_TOKEN` for an authenticated runtime. Pass `--boolean-approval` only if the host explicitly models its managed questions as boolean grants or denials.
4. Run `node verify_sdk.mjs LOOPBACK_URL FILE_URL_TO_SDK` to exercise approval and cancellation through an independent ACP client and real runtime HTTP endpoints.

Use the runtime address displayed by the demo and the file URL for `@agentclientprotocol/sdk/dist/v1/stable/acp.js`.
