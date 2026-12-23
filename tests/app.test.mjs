import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { Shrota } from "../js/engine.js";
import { Romanizer } from "../js/romanize.js";

const samples = JSON.parse(fs.readFileSync(new URL("../samples/samples.json", import.meta.url))).samples;
const benchmarks = JSON.parse(fs.readFileSync(new URL("../benchmarks.json", import.meta.url)));
const tick = () => new Promise(resolve => setImmediate(resolve));
const withResolvers = () => {
  if (typeof Promise.withResolvers === "function") return withResolvers();
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};

// Exercise the actual event handlers with controllable browser API boundaries.
class Element extends EventTarget {
  style = {};
  dataset = {};
  children = [];
  classList = { add() {}, remove() {}, toggle() {} };
  setAttribute(name, value) { this[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  click() { this.dispatchEvent(new Event("click")); }
  scrollIntoView() {}
}

let instance = 0;
async function mount(t) {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const doc = new Element();
  doc.createElement = () => new Element();
  doc.querySelector = get;
  doc.querySelectorAll = s => ["#decoderSeg button", "#styleSeg button"].includes(s) ? [get(s)] : [];
  get("#sampleFilter").value = "all";
  const engine = { meta: {}, dispose: t.mock.fn(), loadLM: async () => true };
  const load = t.mock.method(Shrota, "load", async () => engine);
  const browser = {
    document: doc,
    window: globalThis,
    fetch: async url => ({ ok: true, json: async () => url === "benchmarks.json" ? benchmarks : { samples } }),
    OfflineAudioContext: class {
      async decodeAudioData() {
        return { sampleRate: 16000, numberOfChannels: 1, getChannelData: () => new Float32Array(16000) };
      }
    },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  };
  for (const [key, value] of Object.entries(browser)) {
    const old = globalThis[key];
    globalThis[key] = value;
    t.after(() => { globalThis[key] = old; });
  }
  const timer = globalThis.setTimeout;
  t.mock.method(globalThis, "setTimeout", (...args) => timer(...args).unref());
  await import("../js/app.js?test=" + ++instance);
  await tick();
  return { get, doc, engine, load };
}

test("upload Space opens the chooser once without starting a recording", async t => {
  const { get, doc, load } = await mount(t);
  const open = t.mock.method(get("#file"), "click");
  const event = Object.assign(new Event("keydown", { cancelable: true }), { key: " ", code: "Space" });
  get("#drop").dispatchEvent(event);
  doc.dispatchEvent(event);
  await tick();
  assert.equal(open.mock.callCount(), 1);
  assert.equal(load.mock.callCount(), 0);
});

test("all sample cards match the selected decoder and Roman style", async t => {
  const { get } = await mount(t);
  for (const mode of ["greedy", "beam"]) {
    const decoder = get("#decoderSeg button");
    decoder.dataset.mode = mode;
    decoder.click();
    for (const style of ["standard", "casual"]) {
      const button = get("#styleSeg button");
      button.dataset.style = style;
      button.click();
      const roman = new Romanizer(style);
      const cards = get("#sampleGrid").children;
      assert.equal(cards.length, samples.length);
      cards.forEach((card, i) => {
        const [deva, rom] = card.children[3].children;
        assert.equal(deva.children[1].textContent, samples[i][mode]);
        assert.equal(rom.children[1].textContent, roman.text(samples[i][mode]));
      });
    }
  }
});

test("model and LM show Cancel immediately and lock model switching until cancellation settles", async t => {
  const { get, load, engine } = await mount(t);
  const cancelled = (...args) => new Promise((resolve, reject) => {
    const { signal } = args.at(-1);
    signal.addEventListener("abort", () => reject(signal.reason));
  });
  load.mock.mockImplementationOnce(cancelled);
  for (const kind of ["model", "lm"]) {
    if (kind === "model") get("#loadBtn").click();
    else {
      engine.loadLM = cancelled;
      get("#decoderSeg button").dataset.mode = "beam";
      get("#decoderSeg button").click();
    }
    assert.equal(get("#cancelBtn").hidden, false);
    assert.equal(get("#progress").hidden, false);
    const select = get("#modelSelect");
    assert.equal(select.disabled, true);
    select.value = "model_tiny_v85";
    select.dispatchEvent(new Event("change"));
    assert.equal(select.value, "model_swara");
    await tick();
    get("#cancelBtn").click();
    await tick();
    assert.equal(get("#cancelBtn").hidden, true);
    assert.equal(select.disabled, false);
    if (kind === "model") { get("#loadBtn").click(); await tick(); }
  }
});

test("file jobs reserve decoding, prevent model switches and only retain successful playback URLs", async t => {
  const { get, engine } = await mount(t);
  const create = t.mock.method(URL, "createObjectURL", () => "blob:success");
  const revoke = t.mock.method(URL, "revokeObjectURL", () => {});
  t.mock.method(console, "error", () => {});
  const pending = withResolvers();
  const file = { size: 50, arrayBuffer: t.mock.fn(() => pending.promise) };
  const upload = () => {
    get("#file").files = [file];
    get("#file").dispatchEvent(new Event("change"));
  };
  const inference = withResolvers();
  engine.transcribe = () => inference.promise;
  upload();
  upload();
  assert.equal(file.arrayBuffer.mock.callCount(), 1);
  pending.resolve(new ArrayBuffer(50));
  await tick();
  const select = get("#modelSelect");
  assert.equal(select.disabled, true);
  select.value = "model_tiny_v85";
  select.dispatchEvent(new Event("change"));
  assert.equal(engine.dispose.mock.callCount(), 0);
  assert.equal(select.value, "model_swara");
  inference.reject(new Error("inference failed"));
  await tick();
  assert.equal(create.mock.callCount(), 0);
  engine.transcribe = async () => ({ devanagari: "नेपाल", mode: "greedy" });
  upload(); await tick();
  upload(); await tick();
  assert.equal(create.mock.callCount(), 2);
  assert.deepEqual(revoke.mock.calls[0].arguments, ["blob:success"]);
  select.value = "model_tiny_v85";
  select.dispatchEvent(new Event("change"));
  await tick();
  assert.equal(engine.dispose.mock.callCount(), 1);
});

test("one mic during startup, released after the worklet tail and before final inference", async t => {
  const { get, engine } = await mount(t);
  const permission = withResolvers();
  const stop = t.mock.fn();
  const mediaDevices = { getUserMedia: t.mock.fn(() => permission.promise) };
  const hadNavigator = "navigator" in globalThis;
  if (!hadNavigator) Object.defineProperty(globalThis, "navigator", { configurable: true, writable: true, value: {} });
  Object.defineProperty(globalThis.navigator, "mediaDevices", { configurable: true, value: mediaDevices });
  t.after(() => {
    delete globalThis.navigator.mediaDevices;
    if (!hadNavigator) delete globalThis.navigator;
  });
  const node = { connect() {}, disconnect() {} };
  globalThis.AudioContext = class {
    audioWorklet = { addModule() {} };
    resume() {}
    close() {}
    createGain() { return { ...node, gain: {} }; }
    createAnalyser() { return { getByteTimeDomainData() {} }; }
    createMediaStreamSource() { return node; }
  };
  let processor;
  globalThis.sampleRate = 48000;
  globalThis.AudioWorkletProcessor = class { port = {}; };
  globalThis.registerProcessor = (_, Processor) => { processor = new Processor(); };
  await import("../js/pcm-worklet.js");
  globalThis.AudioWorkletNode = class {
    constructor() {
      this.port = { postMessage: data => processor.port.onmessage({ data }) };
      processor.port.postMessage = data => this.port.onmessage({ data });
    }
    connect() {}
    disconnect() {}
  };
  t.after(() => {
    for (const key of ["AudioContext", "AudioWorkletNode", "AudioWorkletProcessor", "registerProcessor", "sampleRate"]) delete globalThis[key];
  });
  const finished = withResolvers();
  const tail = withResolvers();
  engine.startStream = async ({ audioPort }) => {
    audioPort.onmessage = ({ data }) => tail.resolve(data);
    t.after(() => audioPort.close());
    return { streamingMode: "record-only" };
  };
  engine.stopStream = () => finished.promise;
  const record = get("#recBtn");
  record.click();
  await tick();
  record.click();
  assert.equal(mediaDevices.getUserMedia.mock.callCount(), 1);
  assert.equal(record.disabled, true);
  permission.resolve({ getTracks: () => [{ stop }] });
  await tick();
  assert.equal(get("#recLabel").textContent, "Stop");
  processor.process([[new Float32Array(480)]]);
  record.click();
  assert.equal(stop.mock.callCount(), 1);
  const packet = await tail.promise;
  assert.equal(packet.finalChunk, true);
  assert.equal(packet.pcm.length, 160);
  assert.equal(record.disabled, true);
  finished.resolve({ result: null, pcm: packet.pcm });
  await tick();
  assert.equal(record.disabled, false);
  assert.equal(stop.mock.callCount(), 1);
});
