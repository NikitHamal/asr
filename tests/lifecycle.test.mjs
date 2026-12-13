import assert from "node:assert/strict";
import test from "node:test";
import { Shrota } from "../js/engine.js";

const workers = [];
globalThis.document = { baseURI: "https://example.test/" };
globalThis.Worker = class {
  messages = [];
  constructor() { workers.push(this); }
  postMessage(message) { this.messages.push(message); }
  reply(data = {}) {
    this.onmessage({ data: { type: "response", ok: true, id: this.messages.at(-1).id, data } });
  }
  terminate() { this.terminated = true; }
};

async function load() {
  const ready = Shrota.load();
  workers.at(-1).reply();
  return ready;
}

test("worker failure rejects every pending operation and a fresh worker can load and record", async () => {
  const engine = await load();
  const worker = workers.at(-1);
  const failed = [];
  engine.onFailure = error => failed.push(error.message);
  const pending = [engine.startStream(), engine.transcribe([0]), engine.loadLM()];
  worker.onerror({ message: "crashed" });
  await Promise.all(pending.map(p => assert.rejects(p, /crashed/)));
  assert.deepEqual(failed, ["crashed"]);
  assert.equal(worker.terminated, true);
  await assert.rejects(engine.transcribe([0]), /disposed/);
  const retry = await load();
  const fresh = workers.at(-1);
  assert.notEqual(fresh, worker);
  const start = retry.startStream();
  fresh.reply();
  await start;
  await assert.rejects(retry.startStream(), /already active/);
  await assert.rejects(retry.dispose(), /Stop recording/);
  const stop = retry.stopStream();
  fresh.reply();
  await stop;
  const release = retry.dispose();
  fresh.reply();
  await release;
});

test("only the last owner releases a tier, and disposed handles cannot use it", async () => {
  const a = await load();
  const b = await load();
  const worker = workers.at(-1);
  const count = worker.messages.length;
  await a.dispose();
  assert.equal(worker.messages.length, count);
  await assert.rejects(a.loadLM(), /disposed/);
  const release = b.dispose();
  assert.equal(worker.messages.at(-1).type, "dispose");
  worker.reply();
  await release;
  await b.dispose();
  assert.equal(worker.messages.length, count + 1);
});
