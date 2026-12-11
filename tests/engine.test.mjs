import assert from "node:assert/strict";
import { Shrota, decodeAudio } from "../js/engine.js";
import { SAMPLE_RATE } from "../js/features.js";

function makeAudioBuffer({ sampleRate, channels }) {
  const length = channels[0].length;
  return {
    sampleRate,
    numberOfChannels: channels.length,
    length,
    duration: length / sampleRate,
    getChannelData(c) {
      return channels[c];
    },
  };
}

function saveGlobals() {
  return {
    OfflineAudioContext: globalThis.OfflineAudioContext,
    webkitOfflineAudioContext: globalThis.webkitOfflineAudioContext,
    AudioContext: globalThis.AudioContext,
    webkitAudioContext: globalThis.webkitAudioContext,
    Worker: globalThis.Worker,
  };
}

function restoreGlobals(saved) {
  for (const [k, v] of Object.entries(saved)) {
    if (v === undefined) delete globalThis[k];
    else globalThis[k] = v;
  }
}

// 1. decodeAudio requests 16000 Hz via OfflineAudioContext(1, 1, 16000),
//    honors clone: true (default) vs clone: false, and returns mono 16 kHz directly without copying.
async function testDecodeDirect16kMonoAndCloneOption() {
  const saved = saveGlobals();
  try {
    const oacCalls = [];
    const decodedInputs = [];
    const monoData = new Float32Array([0.1, -0.2, 0.3, -0.4]);

    globalThis.OfflineAudioContext = class MockOAC {
      constructor(ch, len, sr) {
        oacCalls.push({ ch, len, sr });
      }
      async decodeAudioData(ab) {
        decodedInputs.push(ab);
        return makeAudioBuffer({ sampleRate: SAMPLE_RATE, channels: [monoData] });
      }
      startRendering() {
        throw new Error("startRendering should not be called when already at 16 kHz");
      }
    };
    globalThis.AudioContext = class UnusedAC {
      constructor() {
        throw new Error("AudioContext should not be constructed when OfflineAudioContext succeeds");
      }
    };

    const srcBuf = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer;

    // Default (clone: true) must slice input ArrayBuffer
    const outDefault = await decodeAudio(srcBuf);
    assert.equal(oacCalls.length, 1);
    assert.deepEqual(oacCalls[0], { ch: 1, len: 1, sr: 16000 });
    assert.notEqual(decodedInputs[0], srcBuf, "default clone:true must slice arrayBuffer");
    assert.deepEqual(new Uint8Array(decodedInputs[0]), new Uint8Array(srcBuf));
    assert.equal(outDefault, monoData, "mono 16 kHz must return channel 0 directly without copying");

    // Explicit { clone: false } must skip slice(0)
    const outNoClone = await decodeAudio(srcBuf, { clone: false });
    assert.equal(decodedInputs[1], srcBuf, "clone:false must pass original arrayBuffer without slicing");
    assert.equal(outNoClone, monoData);

    console.log("PASS: decodeAudio 16 kHz direct mono, clone:true default, and clone:false zero-copy");
  } finally {
    restoreGlobals(saved);
  }
}

// 2. decodeAudio downmixes 16 kHz stereo directly at 16 kHz without OfflineAudioContext resampling.
async function testDecodeDirect16kStereoDownmix() {
  const saved = saveGlobals();
  try {
    const left = new Float32Array([0.2, 0.4, -0.6, 1.0]);
    const right = new Float32Array([0.6, -0.4, -0.2, 0.0]);
    let renderCalled = false;

    globalThis.OfflineAudioContext = class MockOAC {
      constructor(ch, len, sr) {
        this.sr = sr;
      }
      async decodeAudioData() {
        return makeAudioBuffer({ sampleRate: SAMPLE_RATE, channels: [left, right] });
      }
      startRendering() {
        renderCalled = true;
        throw new Error("should not render");
      }
    };

    const out = await decodeAudio(new ArrayBuffer(8), { clone: false });
    assert.equal(renderCalled, false);
    assert.equal(out.length, 4);
    const expected = [0.4, 0.0, -0.4, 0.5];
    for (let i = 0; i < expected.length; i++) {
      assert.ok(Math.abs(out[i] - expected[i]) < 1e-6, `sample ${i}: got ${out[i]}, expected ${expected[i]}`);
    }

    console.log("PASS: decodeAudio 16 kHz stereo downmix without resampling");
  } finally {
    restoreGlobals(saved);
  }
}

// 3. Fallback: OfflineAudioContext(1, 1, 16000) throws -> AudioContext({ sampleRate: 16000 }) succeeds and closes.
async function testFallbackToAudioContext16k() {
  const saved = saveGlobals();
  try {
    const acCalls = [];
    let closed = false;
    const monoData = new Float32Array([0.25, -0.25]);

    globalThis.OfflineAudioContext = class ThrowingOAC {
      constructor() {
        throw new Error("OfflineAudioContext not supported at 16 kHz");
      }
    };
    globalThis.AudioContext = class MockAC {
      constructor(opts) {
        acCalls.push(opts);
      }
      async decodeAudioData() {
        return makeAudioBuffer({ sampleRate: SAMPLE_RATE, channels: [monoData] });
      }
      close() {
        closed = true;
        return Promise.resolve();
      }
    };

    const out = await decodeAudio(new ArrayBuffer(4), { clone: false });
    assert.equal(acCalls.length, 1);
    assert.deepEqual(acCalls[0], { sampleRate: SAMPLE_RATE });
    assert.equal(closed, true, "AudioContext must be closed after decode");
    assert.equal(out, monoData);

    console.log("PASS: decodeAudio fallback to AudioContext({ sampleRate: 16000 })");
  } finally {
    restoreGlobals(saved);
  }
}

// 4. Fallback: both 16 kHz contexts throw -> default AudioContext() decodes at 48 kHz ->
//    OfflineAudioContext(1, n, 16000) receives buf directly without intermediate mono/tmp copies.
async function testFallbackToDefaultRateAndSinglePassOfflineResample() {
  const saved = saveGlobals();
  try {
    const acCalls = [];
    let closed = false;
    let createBufferCalled = false;
    let attachedSourceBuffer = null;
    const renderedMono = new Float32Array([0.5, -0.5]);
    const decoded48k = makeAudioBuffer({
      sampleRate: 48000,
      channels: [
        new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        new Float32Array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]),
      ],
    });

    let oacConstructCount = 0;
    globalThis.OfflineAudioContext = class PartialOAC {
      constructor(ch, len, sr) {
        oacConstructCount++;
        // Reject initial lightweight 1-frame decode context, allow resample render context
        if (len === 1) throw new Error("1-frame OAC rejected");
        this.ch = ch;
        this.len = len;
        this.sr = sr;
        this.destination = { id: "dest" };
      }
      createBuffer() {
        createBufferCalled = true;
        throw new Error("createBuffer should not be called (no intermediate tmp copy)");
      }
      createBufferSource() {
        return {
          set buffer(b) {
            attachedSourceBuffer = b;
          },
          connect() {},
          start() {},
        };
      }
      async startRendering() {
        return makeAudioBuffer({ sampleRate: SAMPLE_RATE, channels: [renderedMono] });
      }
    };

    globalThis.AudioContext = class DefaultRateAC {
      constructor(opts) {
        acCalls.push(opts);
        if (opts && opts.sampleRate) throw new Error("16 kHz AudioContext not supported");
      }
      async decodeAudioData() {
        return decoded48k;
      }
      close() {
        closed = true;
        return Promise.resolve();
      }
    };

    const out = await decodeAudio(new ArrayBuffer(8), { clone: false });
    assert.equal(oacConstructCount, 2);
    assert.equal(acCalls.length, 2);
    assert.deepEqual(acCalls[0], { sampleRate: SAMPLE_RATE });
    assert.equal(acCalls[1], undefined);
    assert.equal(closed, true);
    assert.equal(createBufferCalled, false, "must not allocate intermediate tmp AudioBuffer");
    assert.equal(attachedSourceBuffer, decoded48k, "must attach decoded AudioBuffer directly to source");
    assert.equal(out, renderedMono, "must return rendered channel 0 directly without extra slice");

    console.log("PASS: decodeAudio fallback to default-rate AudioContext + single-pass OfflineAudioContext");
  } finally {
    restoreGlobals(saved);
  }
}

// 5. Fallback: OfflineAudioContext.startRendering fails -> box-filter resample works for stereo and mono.
async function testBoxFilterFallback() {
  const saved = saveGlobals();
  try {
    // 48 kHz -> 16 kHz (ratio 3): 6 samples -> 2 output samples
    const left = new Float32Array([0.0, 0.3, 0.6, 0.6, 0.9, 1.2]);
    const right = new Float32Array([0.6, 0.3, 0.0, 0.0, 0.3, 0.6]);
    // Downmixed mono = [0.3, 0.3, 0.3, 0.3, 0.6, 0.9]
    // Box-filtered (ratio 3) = [0.3, 0.6]

    globalThis.OfflineAudioContext = class FailingOAC {
      constructor() {
        throw new Error("OfflineAudioContext unsupported");
      }
    };
    globalThis.AudioContext = class LegacyAC {
      constructor(opts) {
        if (opts && opts.sampleRate) throw new Error("custom sampleRate unsupported");
      }
      async decodeAudioData() {
        return makeAudioBuffer({ sampleRate: 48000, channels: [left, right] });
      }
      close() {
        return Promise.resolve();
      }
    };

    const out = await decodeAudio(new ArrayBuffer(8), { clone: false });
    assert.equal(out.length, 2);
    assert.ok(Math.abs(out[0] - 0.3) < 1e-6, `got ${out[0]}`);
    assert.ok(Math.abs(out[1] - 0.6) < 1e-6, `got ${out[1]}`);

    console.log("PASS: decodeAudio box-filter fallback when OfflineAudioContext fails");
  } finally {
    restoreGlobals(saved);
  }
}

// 6. Shrota.prototype.transcribe transfer vs copy behavior.
async function testTranscribeTransferOption() {
  const saved = saveGlobals();
  const posted = [];

  try {
    globalThis.Worker = class MockWorker {
      constructor() {
        this.onmessage = null;
        this.onerror = null;
      }
      postMessage(msg, transfer) {
        posted.push({ msg, transfer });
        queueMicrotask(() => {
          if (this.onmessage) {
            this.onmessage({
              data: {
                type: "response",
                id: msg.id,
                ok: true,
                data: { devanagari: "नमस्ते", romanized: { standard: "namaste", casual: "namaste" }, ms: 1, audioSec: 0.1, mode: "beam", lmError: null },
              },
            });
          }
        });
      }
    };

    const engine = new Shrota("tier-test", { meta: {}, lmReady: true });

    // 6a. transfer: true on full-buffer Float32Array -> zero-copy transfer
    const fullWave = new Float32Array([0.1, 0.2, 0.3, 0.4]);
    await engine.transcribe(fullWave, { mode: "beam", transfer: true });
    assert.equal(posted.length, 1);
    assert.equal(posted[0].msg.wave, fullWave, "transfer:true on full Float32Array must not copy");
    assert.equal(posted[0].transfer[0], fullWave.buffer, "must transfer original wave.buffer");
    assert.deepEqual(posted[0].msg.opts, { mode: "beam" }, "must not forward transfer flag to worker opts");

    // 6b. default (no transfer option) -> copies wave so caller buffer is untouched
    const keepWave = new Float32Array([0.5, 0.6, 0.7, 0.8]);
    await engine.transcribe(keepWave, { mode: "greedy" });
    assert.equal(posted.length, 2);
    assert.notEqual(posted[1].msg.wave, keepWave, "default transcribe must copy wave");
    assert.notEqual(posted[1].transfer[0], keepWave.buffer, "default transcribe must not transfer caller buffer");
    assert.deepEqual(Array.from(posted[1].msg.wave), Array.from(keepWave));

    // 6c. transfer: false explicit -> copies wave
    await engine.transcribe(keepWave, { mode: "beam", transfer: false });
    assert.equal(posted.length, 3);
    assert.notEqual(posted[2].msg.wave, keepWave);
    assert.notEqual(posted[2].transfer[0], keepWave.buffer);

    // 6d. transfer: true on subarray (byteOffset !== 0) -> falls back to copy
    const backing = new Float32Array([1, 2, 3, 4, 5, 6]);
    const subOffset = backing.subarray(2, 5);
    await engine.transcribe(subOffset, { mode: "beam", transfer: true });
    assert.equal(posted.length, 4);
    assert.notEqual(posted[3].msg.wave, subOffset, "subarray with byteOffset !== 0 must copy");
    assert.notEqual(posted[3].transfer[0], backing.buffer, "must not transfer backing buffer of subarray");
    assert.deepEqual(Array.from(posted[3].msg.wave), [3, 4, 5]);

    // 6e. transfer: true on subarray (byteOffset === 0 but byteLength < buffer.byteLength) -> falls back to copy
    const subPrefix = backing.subarray(0, 3);
    await engine.transcribe(subPrefix, { mode: "beam", transfer: true });
    assert.equal(posted.length, 5);
    assert.notEqual(posted[4].msg.wave, subPrefix, "prefix subarray must copy");
    assert.notEqual(posted[4].transfer[0], backing.buffer);
    assert.deepEqual(Array.from(posted[4].msg.wave), [1, 2, 3]);

    // 6f. transfer: true on plain Array -> falls back to Float32Array.from
    await engine.transcribe([0.25, -0.25], { mode: "beam", transfer: true });
    assert.equal(posted.length, 6);
    assert.ok(posted[5].msg.wave instanceof Float32Array);
    assert.deepEqual(Array.from(posted[5].msg.wave), [0.25, -0.25]);

    console.log("PASS: Shrota.prototype.transcribe zero-copy transfer and safe copy fallbacks");
  } finally {
    restoreGlobals(saved);
  }
}

await testDecodeDirect16kMonoAndCloneOption();
await testDecodeDirect16kStereoDownmix();
await testFallbackToAudioContext16k();
await testFallbackToDefaultRateAndSinglePassOfflineResample();
await testBoxFilterFallback();
await testTranscribeTransferOption();

console.log("\nAll 6 engine.js decodeAudio & transcribe test suites passed!");
