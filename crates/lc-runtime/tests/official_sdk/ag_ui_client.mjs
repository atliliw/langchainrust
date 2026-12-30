import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const [base, schemaFile] = process.argv.slice(2);
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
const { EventSchema } = await import(pathToFileURL(schemaFile));

async function json(path, body) {
  const response = await fetch(new URL(path, base), {
    method: body === undefined ? "GET" : "POST",
    ...(body === undefined
      ? {}
      : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    signal: AbortSignal.timeout(10_000),
  });
  assert.ok(response.ok, `request failed for ${path}: ${response.status}`);
  return response.json();
}

function frames(text) {
  return text.trim().split(/\r?\n\r?\n/).filter(Boolean).map((block) => {
    const lines = block.split(/\r?\n/);
    const data = lines.filter((line) => line.startsWith("data: "))
      .map((line) => line.slice(6)).join("\n");
    const id = lines.find((line) => line.startsWith("id: "))?.slice(4);
    return { id, event: EventSchema.parse(JSON.parse(data)) };
  });
}

const { run_id: id } = await json("/v1/runs", { input: "original goal" });
const path = `/v1/runs/${id}`;
let view;
for (let attempt = 0; attempt < 120; attempt += 1) {
  view = await json(`${path}/control`);
  if (view.awaiting_answer) break;
  await new Promise((resolve) => setTimeout(resolve, 25));
}
assert.ok(view.awaiting_answer);
const initial = await fetch(new URL(`${path}/events/stream?format=ag_ui&snapshot=true`, base),
  { signal: AbortSignal.timeout(10000) });
assert.ok(initial.ok);
const reader = initial.body.getReader();
const decoder = new TextDecoder();
let first = "";
try {
  while (!first.includes("\n\n")) {
    const chunk = await reader.read();
    assert.ok(!chunk.done);
    first += decoder.decode(chunk.value, { stream: true });
  }
} finally {
  await reader.cancel();
}
const [snapshot] = frames(first);
assert.equal(snapshot.event.type, "STATE_SNAPSHOT");
assert.equal(snapshot.event.snapshot.control.awaiting_answer, true);
assert.equal(snapshot.event.snapshot.control.generation, view.generation);
assert.match(snapshot.id, /^\d+$/);

const edit = await json(`${path}/control`, {
  id: "revise", expected: view.version, action: { type: "revise", text: "updated goal" },
});
assert.equal(edit.status, "accepted");
await json(`${path}/control`, {
  id: "answer", expected: edit.version,
  action: { type: "answer", key: "review", generation: view.generation, value: true },
});
const resumed = await fetch(new URL(`${path}/events/stream?format=ag_ui&snapshot=true`, base), {
  headers: { "Last-Event-ID": snapshot.id },
  signal: AbortSignal.timeout(10000),
});
assert.ok(resumed.ok);
const next = frames(await resumed.text());
assert.ok(next.every((row) => Number(row.id) > Number(snapshot.id)));
assert.ok(next.some((row) => row.event.type === "CUSTOM"
  && row.event.value.event === "managed_control_observed"));
const finalView = await json(`${path}/control`);
assert.equal(finalView.applied, 2);
const result = await json(path);
assert.match(result.output, /updated goal/);
assert.equal(next.at(-1).event.type, "RUN_FINISHED");
console.log("Official AG-UI schema validated snapshot, reconnect and terminal events.");
