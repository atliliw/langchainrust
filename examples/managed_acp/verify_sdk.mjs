import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { tmpdir } from "node:os";
import { mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { createServer } from "node:http";
import { Readable, Writable } from "node:stream";
import { fileURLToPath } from "node:url";

const [url, sdk] = process.argv.slice(2);
const { ClientApp, ndJsonStream, PROTOCOL_VERSION } = await import(sdk);
const cwd = await mkdtemp(join(tmpdir(), "lc-acp-test-"));
let lost, missedLookup = false, conflictedCancel = false, admitted = 0;
const proxy = createServer(async (incoming, out) => {
  try {
    const parts = [];
    for await (const part of incoming) parts.push(part);
    const body = Buffer.concat(parts);
    if (incoming.method === "GET" && incoming.url === lost && !missedLookup) {
      missedLookup = true;
      out.writeHead(503).end();
      return;
    }
    if (incoming.method === "POST" && incoming.url.endsWith("/cancel") && !conflictedCancel) {
      conflictedCancel = true;
      out.writeHead(409).end();
      return;
    }
    const res = await fetch(new URL(incoming.url, url), {
      method: incoming.method, ...(body.length ? {body} : {}),
      headers: { "Content-Type": "application/json" },
    });
    const bytes = Buffer.from(await res.arrayBuffer());
    if (res.ok && incoming.method === "POST" && incoming.url === "/v1/runs") {
      admitted += 1;
      if (!lost) {
        lost = "/v1/runs/" + JSON.parse(bytes).run_id;
        out.destroy();
        return;
      }
    }
    out.writeHead(res.status, { "Content-Type": "application/json" }).end(bytes);
  } catch {
    out.writeHead(502).end();
  }
});
proxy.listen(0, "127.0.0.1");
await once(proxy, "listening");
const bridgeUrl = `http://127.0.0.1:${proxy.address().port}`;
const adapter = spawn(process.execPath, [
  fileURLToPath(new URL("./bridge.mjs", import.meta.url)), bridgeUrl, cwd, sdk, "--boolean-approval",
], { windowsHide: true, stdio: ["pipe", "pipe", "inherit"] });
const exited = once(adapter, "exit");
const client = new ClientApp();
let currentAction = "allow";
let cancelAck;
const updates = [];
client.onNotification("session/update", ({ params }) => { updates.push(params); });
client.onRequest("session/request_permission", async ({ params }) => {
  assert.ok(params.toolCall.toolCallId);
  if (currentAction === "cancel") {
    await connection.agent.notify("session/cancel", { sessionId: params.sessionId });
    cancelAck = true;
    return { outcome: { outcome: "cancelled" } };
  }
  return { outcome: { outcome: "selected", optionId: currentAction } };
});
const connection = client.connect(ndJsonStream(Writable.toWeb(adapter.stdin), Readable.toWeb(adapter.stdout)));
const watchdog = setTimeout(() => adapter.kill(), 20000);
try {
  const init = await connection.agent.request("initialize", { protocolVersion: PROTOCOL_VERSION, clientCapabilities: {} });
  assert.equal(init.protocolVersion, PROTOCOL_VERSION);
  const { sessionId } = await connection.agent.request("session/new", { cwd, mcpServers: [] });
  const accepted = await connection.agent.request("session/prompt", {
    sessionId, prompt: [{ type: "text", text: "verify approval" }],
  });
  assert.equal(accepted.stopReason, "end_turn");
  assert.ok(updates.some(({ update }) => update.content?.text?.includes("verify approval")));
  currentAction = "cancel";
  const cancelled = await connection.agent.request("session/prompt", {
    sessionId, prompt: [{ type: "text", text: "cancel before approval" }],
  });
  assert.equal(cancelAck, true);
  assert.equal(cancelled.stopReason, "cancelled");
  assert.ok(updates.some(({ update }) => update.sessionUpdate === "plan"));
  await connection.agent.request("session/close", { sessionId });
  assert.ok(admitted === 2 && missedLookup && conflictedCancel);
  console.log("Official ACP v1 SDK verified prompting, approval, progress and cancellation after injected transport faults.");
} finally {
  clearTimeout(watchdog);
  connection.close();
  adapter.stdin.end();
  const fallback = setTimeout(() => adapter.kill(), 3000);
  await exited;
  clearTimeout(fallback);
  proxy.close();
  proxy.closeAllConnections();
  await rm(cwd, { recursive: true, force: true });
}
