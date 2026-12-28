// Every model folder must be complete: files that exist, a rev that belongs to them, and a GGUF or the reason why not.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { deriveCacheVersion } from "../js/asr-worker.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const REMAKE = "run scripts/make_shrota_gguf.py from the Shrota repository";
const list = v => (Array.isArray(v) ? v : v ? [v] : []);

const models = fs.readdirSync(ROOT).filter(d => d.startsWith("model") && fs.existsSync(path.join(ROOT, d, "meta.json")));
assert.ok(models.length > 0, "no models found");

for (const name of models) {
  test(`${name} is complete`, () => {
    const file = f => path.join(ROOT, name, f);
    const meta = JSON.parse(fs.readFileSync(file("meta.json"), "utf8"));
    const files = [...(meta.parts || ["model.int8.onnx"]), ...list(meta.stream_onnx), ...list(meta.aed_onnx), ...list(meta.gguf_file), ...list(meta.aed_gguf)];
    for (const f of files) assert.ok(fs.existsSync(file(f)), `${f} is missing`);

    const hash = createHash("sha256");
    for (const f of files) hash.update(fs.readFileSync(file(f)));
    assert.equal(meta.rev, hash.digest("hex").slice(0, 16), `the model files changed since they were checked: ${REMAKE}`);
    assert.equal(deriveCacheVersion(meta), meta.rev, "visitors must get a new model even when its version text stayed the same");

    assert.ok(meta.gguf_file || meta.gguf_skip, `no GGUF and no gguf_skip that says why: ${REMAKE}`);
    if (meta.gguf_file && meta.aed_onnx) assert.ok(meta.aed_gguf, `the rescorer has no GGUF: ${REMAKE}`);
    if (meta.gguf_file) {
      const gate = meta.fleurs_gate;
      assert.ok(gate && typeof gate === "object" && !Array.isArray(gate), `missing fleurs_gate metadata: ${REMAKE}`);
      assert.equal(gate.status, "passed", `fleurs_gate.status must be "passed": ${REMAKE}`);
      assert.ok(Number.isInteger(gate.stride) && gate.stride >= 1, `fleurs_gate.stride must be an integer >= 1: ${REMAKE}`);
      assert.equal(typeof gate.streaming, "boolean", `fleurs_gate.streaming must be a boolean: ${REMAKE}`);
    }
  });
}
