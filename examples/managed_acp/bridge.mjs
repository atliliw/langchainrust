import { randomUUID } from "node:crypto";
import { realpath } from "node:fs/promises";
import { Readable, Writable } from "node:stream";
import { setTimeout as delay } from "node:timers/promises";

const [base, workspace, sdkPath, option] = process.argv.slice(2);
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(base ?? "") || !workspace || !sdkPath
    || (option !== undefined && option !== "--boolean-approval")) {
  console.error("Usage: node bridge.mjs http://127.0.0.1:PORT WORKSPACE ACP_SDK_FILE [--boolean-approval]");
  process.exit(2);
}
const { AgentApp, ndJsonStream, RequestError, PROTOCOL_VERSION } = await import(sdkPath);
const cwd = await realpath(workspace);
const token = process.env.LC_ACP_TOKEN;
const app = new AgentApp();
const sessions = new Map();
let initialized = false;

async function request(path, body) {
  const response = await fetch(new URL(path, base), {
    method: body === undefined ? "GET" : "POST",
    headers: {
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
    redirect: "error",
    signal: AbortSignal.timeout(5000),
  });
  if (!response.ok) {
    const error = new RequestError(-32000, `Runtime request failed (${response.status})`);
    error.httpStatus = response.status;
    throw error;
  }
  return response.json().catch(() => null);
}

const terminal = (view) => ["succeeded", "failed", "cancelled"].includes(view?.phase);

async function resolveAdmission(state) {
  for (const wait of [0, 100, 250, 500]) {
    await delay(wait);
    const run = await request(state.path).catch(() => null);
    if (run?.run_id === state.runId) {
      state.admitted = true;
      return;
    }
  }
  throw new RequestError(-32000, "Task admission remains unknown", { runId: state.runId });
}

async function cancel(state) {
  state.abort.abort();
  if (state.submitting || (!state.admitted && !state.ambiguous)) return;
  if (!state.admitted) await resolveAdmission(state);
  state.cancelling ??= (async () => {
    for (const wait of [0, 100, 250]) {
      await delay(wait);
      try { await request(`${state.path}/cancel`, {}); return; }
      catch {
        if (terminal(await request(state.path).catch(() => null))) return;
      }
    }
    throw new RequestError(-32000, "Cancellation unconfirmed", { runId: state.runId });
  })().catch((error) => {
    state.cancelling = undefined;
    throw error;
  });
  await state.cancelling;
}

async function approval(client, sessionId, state, control) {
  const signal = AbortSignal.any([state.abort.signal, AbortSignal.timeout(120_000)]);
  try {
    const { outcome } = await client.request("session/request_permission", {
      sessionId,
      toolCall: {
        toolCallId: `${state.runId}:${control.generation}`,
        title: "Approve managed task",
        status: "pending",
      },
      options: [
        { optionId: "allow", name: "Allow once", kind: "allow_once" },
        { optionId: "reject", name: "Reject once", kind: "reject_once" },
      ],
    }, { cancellationSignal: signal, stopWaitingOnCancel: true });
    if (outcome.outcome !== "selected") return null;
    if (outcome.optionId === "allow") return true;
    if (outcome.optionId === "reject") return false;
    return null;
  } catch (error) {
    if (signal.aborted) return null;
    throw error;
  }
}

function session(id) {
  const state = sessions.get(id);
  if (!state) throw RequestError.invalidParams(undefined, "Unknown session");
  return state;
}

app.onRequest("initialize", ({ params }) => {
  if (params.protocolVersion !== PROTOCOL_VERSION) {
    throw RequestError.invalidParams(undefined, "ACP v1 is required");
  }
  initialized = true;
  return {
    protocolVersion: PROTOCOL_VERSION,
    agentCapabilities: { loadSession: false },
    agentInfo: { name: "langchainrust-managed", version: "0.38.0" },
  };
});
app.onRequest("session/new", async ({ params }) => {
  if (!initialized) throw new RequestError(-32000, "Initialize first");
  const requested = await realpath(params.cwd).catch(() => null);
  if (requested !== cwd || params.mcpServers?.length || params.additionalDirectories?.length) {
    throw RequestError.invalidParams(undefined, "Workspace or MCP configuration does not match this bridge");
  }
  if (sessions.size >= 128) throw new RequestError(-32000, "Session limit reached");
  const sessionId = randomUUID();
  sessions.set(sessionId, { history: [] });
  return { sessionId };
});
app.onNotification("session/cancel", async ({ params }) => {
  const state = sessions.get(params.sessionId)?.active;
  if (!state) return;
  await cancel(state).catch(() => {});
  if (state.finished && state.admitted && terminal(await request(state.path).catch(() => null))) {
    const holder = sessions.get(params.sessionId);
    if (holder?.active === state) holder.active = undefined;
  }
});
app.onRequest("session/close", async ({ params }) => {
  const known = session(params.sessionId);
  if (known.active) await cancel(known.active);
  sessions.delete(params.sessionId);
  return {};
});
app.onRequest("session/prompt", async ({ params, client, signal }) => {
  const activeSession = session(params.sessionId);
  if (activeSession.active) throw new RequestError(-32000, "A prompt is already active in this session");
  if (!params.prompt.length || !params.prompt.every((block) => block.type === "text")) {
    throw RequestError.invalidParams(undefined, "Only text prompt blocks are supported");
  }
  const input = params.prompt.map((block) => block.text).join("\n");
  if (!input.trim() || Buffer.byteLength(input) > 16000) {
    throw RequestError.invalidParams(undefined, "A nonempty text prompt of at most 16000 bytes is required");
  }

  const runId = randomUUID();
  const path = `/v1/runs/${runId}`;
  const state = { runId, path, abort: new AbortController(), admitted: false };
  activeSession.active = state;
  const cancelFromClient = () => void cancel(state).catch(() => {});
  signal.addEventListener("abort", cancelFromClient, { once: true });
  if (signal.aborted) cancelFromClient();
  try {
    if (state.abort.signal.aborted) return { stopReason: "cancelled" };
    const history = activeSession.history;
    const prompt = history.length ? JSON.stringify({ previousTurns: history, currentUserPrompt: input }) : input;
    state.submitting = true;
    try {
      await request("/v1/runs", { input: prompt, run_id: runId });
      state.admitted = true;
    } catch (error) {
      if ([400, 401, 403, 422].includes(error.httpStatus)) throw error;
      state.ambiguous = true;
      await resolveAdmission(state);
    } finally {
      state.submitting = false;
    }
    let lastPhase;
    for (;;) {
      let cancellationError;
      if (state.abort.signal.aborted) {
        try { await cancel(state); } catch (error) { cancellationError = error; }
      }
      const run = await request(path);
      if (cancellationError && !["succeeded", "failed", "cancelled"].includes(run.phase)) {
        throw cancellationError;
      }
      if (run.phase !== lastPhase && ["queued", "running", "paused", "succeeded"].includes(run.phase)) {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "plan",
            entries: [{
              content: run.phase === "paused" ? "Managed task is waiting" : "Managed task",
              priority: "high",
              status: run.phase === "queued" ? "pending" : run.phase === "succeeded" ? "completed" : "in_progress",
            }],
          },
        });
        lastPhase = run.phase;
      }
      state.terminal = terminal(run);
      switch (run.phase) {
        case "succeeded": {
          const output = run.output ?? "";
          activeSession.history = [...history, { user: input, assistant: output }].slice(-8);
          while (Buffer.byteLength(JSON.stringify(activeSession.history)) > 24000) activeSession.history.shift();
          if (output) await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: output } },
          });
          return { stopReason: "end_turn" };
        }
        case "cancelled":
          return { stopReason: "cancelled" };
        case "failed":
          throw new RequestError(-32000, "Managed run failed");
        case "paused":
          if (!state.abort.signal.aborted) {
            const control = await request(`${path}/control`);
            if (control.awaiting_answer && control.generation !== state.answered) {
              if (option !== "--boolean-approval") {
                throw new RequestError(-32000, "Managed run awaits input in the runtime");
              }
              const answer = await approval(client, params.sessionId, state, control);
              if (answer === null || state.abort.signal.aborted) {
                await cancel(state);
                break;
              }
              await request(`${path}/control`, {
                id: randomUUID(), expected: control.version, action: {
                  type: "answer", generation: control.generation, key: control.key, value: answer,
                },
              });
              state.answered = control.generation;
            }
          }
          break;
        default:
          break;
      }
      await delay(100);
    }
  } catch (error) {
    if (state.admitted && !state.terminal && state.abort.signal.aborted) {
      await cancel(state).catch(() => {});
      state.terminal = terminal(await request(state.path).catch(() => null));
    }
    if ((state.admitted || state.ambiguous) && !state.terminal) {
      throw new RequestError(-32000, error.message, { runId, state: "recoverable" });
    }
    throw error;
  } finally {
    signal.removeEventListener("abort", cancelFromClient);
    state.finished = true;
    if (state.terminal || (!state.admitted && !state.ambiguous)) activeSession.active = undefined;
  }
});

const stream = ndJsonStream(Writable.toWeb(process.stdout), Readable.toWeb(process.stdin), {
  maxMessageBytes: 128 * 1024,
});
const connection = app.connect(stream);
await connection.closed;
await Promise.allSettled([...sessions.values()].filter((s) => s.active).map((s) => cancel(s.active)));
