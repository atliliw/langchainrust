import { createServer } from "node:http";
import { createRequire } from "node:module";
import { resolve } from "node:path";

// Use the official SDK installed outside the repository.
const require = createRequire(resolve(process.env.MCP_TASKS_SDK_HOME, "package.json"));
const z = require("zod/v4");
const { McpServer, createMcpHandler } = require("@modelcontextprotocol/server");
const { InMemoryTaskStore, TasksExtension } = require("@modelcontextprotocol/server/ext/tasks");

const store = new InMemoryTaskStore();
const tasks = new TasksExtension(store);
let toolCalls = 0;
let answersObserved = 0;
const handler = createMcpHandler(() => {
  const server = new McpServer({ name: "managed-tasks-peer", version: "1.0.0" }, { extensions: [tasks] });
  server.registerTool("review", { inputSchema: z.object({}) }, async (_args, ctx) => {
    toolCalls += 1;
    const task = await tasks.create(ctx, { ttlMs: 120_000, pollIntervalMs: 50 });
    const handle = store.handle(task.taskId);
    void handle.requireInput({
      approval: {
        method: "elicitation/create",
        params: {
          mode: "form",
          message: "Choose an approval code",
          requestedSchema: {
            type: "object",
            properties: { code: { type: "string" } },
            required: ["code"],
          },
        },
      },
    }).then((result) => {
      answersObserved += 1;
      const choice = result.approval;
      return handle.complete({
        content: [{ type: "text", text: choice.action === "accept" ? choice.content.code : "denied" }],
      });
    }).catch(() => {});
    return task;
  });
  return server;
});

const listener = createServer(async (incoming, response) => {
  try {
    if (incoming.method === "GET" && incoming.url === "/counts") {
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ toolCalls, answersObserved }));
      return;
    }
    if (incoming.method !== "POST" || incoming.url !== "/mcp") {
      response.writeHead(404).end();
      return;
    }
    const chunks = [];
    let total = 0;
    for await (const chunk of incoming) {
      total += chunk.length;
      if (total > 64 * 1024) {
        response.writeHead(413).end();
        return;
      }
      chunks.push(chunk);
    }
    const address = listener.address();
    const headers = new Headers();
    for (const [key, value] of Object.entries(incoming.headers)) {
      if (value !== undefined) headers.set(key, Array.isArray(value) ? value.join(", ") : value);
    }
    const request = new Request(`http://127.0.0.1:${address.port}/mcp`, {
      method: "POST",
      headers,
      body: Buffer.concat(chunks),
    });
    const result = await handler.fetch(request);
    response.writeHead(result.status, Object.fromEntries(result.headers.entries()));
    if (result.body) {
      for await (const piece of result.body) {
        response.write(piece);
      }
    }
    response.end();
  } catch (error) {
    console.error(error.message);
    if (!response.headersSent) response.writeHead(500);
    response.end();
  }
});
listener.listen(0, "127.0.0.1", () => {
  console.log(`http://127.0.0.1:${listener.address().port}`);
});
