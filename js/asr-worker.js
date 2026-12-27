// Dedicated ES module Web Worker for Shrota ASR:
// Hosts ONNX Runtime Web, log-mel feature extraction,
// stateful 320 ms chunk streaming, off-main-thread sliding-window fallback, CTC decoding, and romanization.
import * as ort from "../vendor/ort.wasm.min.mjs";
import { enhanceWave, StreamingWhisperAGC } from "./audio-enhance.js";
import { logMel, StreamingLogMel, SAMPLE_RATE, HOP_LENGTH, N_MELS } from "./features.js";
import { greedy, beamSearch, beamSearchNBest, piecesToText, postprocessBoundaries } from "./ctc.js";
import { loadLM, openShrotaCache, buildCacheKey, createAbortError, isAbortError } from "./lm.js";
import { Romanizer } from "./romanize.js";
import { createShrotaConformerSession, createShrotaAedSession, preloadShrotaWasm } from "./gguf_session.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
// Use up to four threads on isolated hosts, and one thread otherwise.
ort.env.wasm.numThreads = (globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined")
  ? Math.min(4, globalThis.navigator?.hardwareConcurrency || 2)
  : 1;
ort.env.wasm.proxy = false;

const MAX_SEG = 22.0; // s; offline full-context encoder splits longer audio at quietest point
const SUB_SAMPLES = 4 * HOP_LENGTH; // 640 samples = 4 mel frames = 1 encoder frame
const STREAM_FRAMES_PER_SEC = SAMPLE_RATE / SUB_SAMPLES; // 25 Hz encoder frame rate
const MAX_STREAM_SEG_FRAMES = Math.round(MAX_SEG * STREAM_FRAMES_PER_SEC); // 550 frames = 22.0 s
const MIN_STREAM_SEG_FRAMES = 75; // 3.0 s minimum speech window before silence pause split
const STREAM_BLANK_PAUSE_FRAMES = 15; // 0.6 s consecutive CTC blank frames
const PART_CONCURRENCY = 4;
const STATUS_MIN_INTERVAL_MS = 100;
const STATUS_MIN_BYTES = 1e6;

const tiers = new Map();
const activeControllers = new Map();
const rom = { standard: new Romanizer("standard"), casual: new Romanizer("casual") };
let activeStream = null;
const DEFAULT_WASM_BINARY_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort-wasm-simd-threaded.wasm";
let wasmBinaryPromise = null;
let wasmRuntimeInitialized = false;

function getWasmBinaryUrl() {
  const paths = ort.env.wasm.wasmPaths;
  if (typeof paths === "string" && paths.length > 0) {
    return new URL("ort-wasm-simd-threaded.wasm", paths).href;
  }
  if (paths && typeof paths === "object" && paths.wasm) {
    return typeof paths.wasm === "string" ? paths.wasm : paths.wasm.href;
  }
  return DEFAULT_WASM_BINARY_URL;
}

function prefetchWasmBinary() {
  if (wasmRuntimeInitialized) return Promise.resolve(null);
  if (!wasmBinaryPromise) {
    const url = getWasmBinaryUrl();
    wasmBinaryPromise = fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
        return r.arrayBuffer();
      })
      .catch((err) => {
        console.warn("WASM prefetch failed; falling back to ort.env.wasm.wasmPaths:", err);
        wasmBinaryPromise = null;
        return null;
      });
  }
  return wasmBinaryPromise;
}

function postStatus(requestId, text) {
  if (typeof self !== "undefined" && typeof self.postMessage === "function") {
    self.postMessage({ type: "status", id: requestId, text });
  }
}

async function fetchJson(url, signal = null) {
  let r;
  try {
    r = await fetch(url, signal ? { signal } : undefined);
  } catch (err) {
    if (signal?.aborted || isAbortError(err)) throw createAbortError();
    throw err;
  }
  if (!r.ok) throw new Error("missing " + url);
  return r.json();
}

export function deriveCacheVersion(meta) {
  if (!meta || typeof meta !== "object") return "v5";
  return String(meta.rev || meta.version || meta.build || meta.label || "v5");
}

function parseContentLength(resp) {
  const enc = resp.headers && resp.headers.get("content-encoding");
  if (enc && enc.toLowerCase() !== "identity") return null;
  const raw = resp.headers && resp.headers.get("content-length");
  if (!raw || !/^\d+$/.test(raw.trim())) return null;
  const n = Number(raw.trim());
  return Number.isSafeInteger(n) && n >= 0 ? n : null;
}

async function runBounded(items, limit, worker) {
  const results = new Array(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const idx = next++;
      results[idx] = await worker(items[idx], idx);
    }
  });
  await Promise.all(workers);
  return results;
}

function createProgressReporter(onStatus, fallbackTotal) {
  let lastTime = -Infinity;
  let lastBytes = 0;
  return (got, total = fallbackTotal) => {
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (now - lastTime >= STATUS_MIN_INTERVAL_MS || got - lastBytes >= STATUS_MIN_BYTES) {
      lastTime = now;
      lastBytes = got;
      onStatus(`Downloading acoustic model… ${(got / 1e6).toFixed(0)}${total ? " / " + (total / 1e6).toFixed(0) : ""} MB`);
    }
  };
}

async function readPartToBuffer(resp, onChunk, signal = null) {
  if (signal?.aborted) throw createAbortError();
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (signal?.aborted) throw createAbortError();
    onChunk(buf.length);
    return buf;
  }
  const len = parseContentLength(resp);
  const rd = resp.body.getReader();
  const onAbort = () => {
    rd.cancel().catch(() => {});
  };
  if (signal) signal.addEventListener("abort", onAbort, { once: true });
  try {
    if (len !== null) {
      let out = new Uint8Array(len);
      let offset = 0;
      let overflow = null;
      for (;;) {
        if (signal?.aborted) throw createAbortError();
        const { done, value } = await rd.read();
        if (signal?.aborted) throw createAbortError();
        if (done) break;
        if (!overflow && offset + value.length <= len) {
          out.set(value, offset);
          offset += value.length;
        } else {
          if (!overflow) {
            overflow = offset > 0 ? [out.subarray(0, offset)] : [];
            out = null;
          }
          overflow.push(value);
          offset += value.length;
        }
        onChunk(value.length);
      }
      if (overflow) {
        const merged = new Uint8Array(offset);
        let o = 0;
        for (const c of overflow) {
          merged.set(c, o);
          o += c.length;
        }
        return merged;
      }
      return offset === len ? out : out.subarray(0, offset);
    }
    const chunks = [];
    let partGot = 0;
    for (;;) {
      if (signal?.aborted) throw createAbortError();
      const { done, value } = await rd.read();
      if (signal?.aborted) throw createAbortError();
      if (done) break;
      chunks.push(value);
      partGot += value.length;
      onChunk(value.length);
    }
    const out = new Uint8Array(partGot);
    let o = 0;
    for (const c of chunks) {
      out.set(c, o);
      o += c.length;
    }
    return out;
  } catch (err) {
    if (signal?.aborted) throw createAbortError();
    throw err;
  } finally {
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

async function readPartIntoSlice(resp, target, baseOffset, expectedLen, partName, onChunk, signal = null) {
  if (signal?.aborted) throw createAbortError();
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (signal?.aborted) throw createAbortError();
    if (buf.length !== expectedLen) throw new Error(`size mismatch for ${partName}`);
    target.set(buf, baseOffset);
    onChunk(buf.length);
    return;
  }
  const rd = resp.body.getReader();
  const onAbort = () => {
    rd.cancel().catch(() => {});
  };
  if (signal) signal.addEventListener("abort", onAbort, { once: true });
  let partGot = 0;
  try {
    for (;;) {
      if (signal?.aborted) throw createAbortError();
      const { done, value } = await rd.read();
      if (signal?.aborted) throw createAbortError();
      if (done) break;
      if (partGot + value.length > expectedLen) {
        rd.cancel().catch(() => {});
        throw new Error(`size mismatch for ${partName}`);
      }
      target.set(value, baseOffset + partGot);
      partGot += value.length;
      onChunk(value.length);
    }
  } catch (err) {
    if (signal?.aborted) throw createAbortError();
    throw err;
  } finally {
    if (signal) signal.removeEventListener("abort", onAbort);
  }
  if (partGot !== expectedLen) throw new Error(`size mismatch for ${partName}`);
}

async function putCachedBytes(cache, cacheKey, bytes) {
  if (!cache || !bytes) return;
  try {
    await cache.delete?.(cacheKey, { ignoreSearch: true }); // older versions of the same file
    await cache.put(
      cacheKey,
      new Response(bytes, {
        status: 200,
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(bytes.byteLength),
        },
      })
    );
  } catch {
    /* ignore quota or restricted storage errors */
  }
}

async function fetchParts(
  baseUrl,
  parts,
  fallbackTotal,
  onStatus,
  concurrency = PART_CONCURRENCY,
  { signal = null, cacheVersion = null } = {}
) {
  if (signal?.aborted) throw createAbortError();
  let got = 0;
  const report = createProgressReporter(onStatus, fallbackTotal);
  const cache = await openShrotaCache();

  if (parts.length === 1) {
    const url = new URL(parts[0], baseUrl).href;
    const cacheKey = buildCacheKey(url, cacheVersion);
    if (cache) {
      try {
        const hit = await cache.match(cacheKey);
        if (hit && hit.ok) {
          if (signal?.aborted) throw createAbortError();
          onStatus("Loading cached acoustic model…");
          const cachedBytes = new Uint8Array(await hit.arrayBuffer());
          if (signal?.aborted) throw createAbortError();
          return cachedBytes;
        }
      } catch (err) {
        if (isAbortError(err)) throw err;
      }
    }
    let resp;
    try {
      resp = await fetch(url, signal ? { signal } : undefined);
    } catch (err) {
      if (signal?.aborted || isAbortError(err)) throw createAbortError();
      throw err;
    }
    if (!resp.ok) throw new Error("missing " + parts[0]);
    const len = parseContentLength(resp);
    const effectiveTotal = len ?? fallbackTotal;
    const bytes = await readPartToBuffer(
      resp,
      (n) => {
        got += n;
        report(got, effectiveTotal);
      },
      signal
    );
    if (!signal?.aborted) await putCachedBytes(cache, cacheKey, bytes);
    return bytes;
  }

  if (cache) {
    try {
      const cachedParts = await Promise.all(
        parts.map(async (part) => {
          const url = new URL(part, baseUrl).href;
          const hit = await cache.match(buildCacheKey(url, cacheVersion));
          return hit && hit.ok ? new Uint8Array(await hit.arrayBuffer()) : null;
        })
      );
      if (cachedParts.every(Boolean)) {
        if (signal?.aborted) throw createAbortError();
        onStatus("Loading cached acoustic model…");
        const total = cachedParts.reduce((s, b) => s + b.byteLength, 0);
        const all = new Uint8Array(total);
        let off = 0;
        for (const b of cachedParts) {
          all.set(b, off);
          off += b.byteLength;
        }
        return all;
      }
    } catch (err) {
      if (isAbortError(err)) throw err;
    }
  }

  const partLengths = await runBounded(parts, concurrency, async (part) => {
    if (signal?.aborted) throw createAbortError();
    try {
      const url = new URL(part, baseUrl).href;
      const resp = await fetch(url, signal ? { method: "HEAD", signal } : { method: "HEAD" });
      if (resp.body && typeof resp.body.cancel === "function") resp.body.cancel().catch(() => {});
      return resp.ok ? parseContentLength(resp) : null;
    } catch (err) {
      if (signal?.aborted || isAbortError(err)) throw createAbortError();
      return null;
    }
  });

  if (partLengths.every((n) => n !== null)) {
    const offsets = new Array(parts.length);
    let totalBytes = 0;
    for (let i = 0; i < parts.length; i++) {
      offsets[i] = totalBytes;
      totalBytes += partLengths[i];
    }
    const all = new Uint8Array(totalBytes);
    const effectiveTotal = totalBytes || fallbackTotal;
    await runBounded(parts, concurrency, async (part, i) => {
      const url = new URL(part, baseUrl).href;
      let resp;
      try {
        resp = await fetch(url, signal ? { signal } : undefined);
      } catch (err) {
        if (signal?.aborted || isAbortError(err)) throw createAbortError();
        throw err;
      }
      if (!resp.ok) throw new Error("missing " + part);
      await readPartIntoSlice(
        resp,
        all,
        offsets[i],
        partLengths[i],
        part,
        (n) => {
          got += n;
          report(got, effectiveTotal);
        },
        signal
      );
      if (!signal?.aborted) {
        await putCachedBytes(cache, buildCacheKey(url, cacheVersion), all.subarray(offsets[i], offsets[i] + partLengths[i]));
      }
    });
    return all;
  }

  const partBufs = await runBounded(parts, concurrency, async (part) => {
    const url = new URL(part, baseUrl).href;
    let resp;
    try {
      resp = await fetch(url, signal ? { signal } : undefined);
    } catch (err) {
      if (signal?.aborted || isAbortError(err)) throw createAbortError();
      throw err;
    }
    if (!resp.ok) throw new Error("missing " + part);
    const buf = await readPartToBuffer(
      resp,
      (n) => {
        got += n;
        report(got, fallbackTotal);
      },
      signal
    );
    if (!signal?.aborted) await putCachedBytes(cache, buildCacheKey(url, cacheVersion), buf);
    return buf;
  });
  const all = new Uint8Array(got);
  let off = 0;
  for (let i = 0; i < partBufs.length; i++) {
    all.set(partBufs[i], off);
    off += partBufs[i].length;
    partBufs[i] = null;
  }
  return all;
}

function resolveStreamCfg(meta, streamSession) {
  const cfg = Object.assign(
    {
      chunk_frames: 8,
      left_chunks: 32,
      n_layers: 12,
      n_heads: 4,
      d_model: 256,
      conv_kernel: 15,
      n_mels: N_MELS,
    },
    meta.stream_cfg || {}
  );
  // Prefer concrete tensor shapes from ONNX metadata when exposed by ort-web
  const im = streamSession && streamSession.inputMetadata;
  if (Array.isArray(im)) {
    const byName = Object.fromEntries(im.map((m) => [m.name, m.shape]));
    if (Array.isArray(byName.cache_k) && byName.cache_k.length === 5) {
      const [nl, , nh, lmax, dh] = byName.cache_k;
      if (nl > 0) cfg.n_layers = nl;
      if (nh > 0) cfg.n_heads = nh;
      if (lmax > 0) cfg.max_cache_len = lmax;
      if (nh > 0 && dh > 0) cfg.d_model = nh * dh;
    }
    if (Array.isArray(byName.cache_conv) && byName.cache_conv.length === 4) {
      const [, , dm, km1] = byName.cache_conv;
      if (dm > 0) cfg.d_model = dm;
      if (km1 > 0) cfg.conv_kernel = km1 + 1;
    }
    if (Array.isArray(byName.cache_sub1) && byName.cache_sub1.length === 3 && byName.cache_sub1[1] > 0) {
      cfg.n_mels = byName.cache_sub1[1];
    }
  }
  if (!cfg.max_cache_len) cfg.max_cache_len = Math.max(1, cfg.left_chunks * cfg.chunk_frames);
  return cfg;
}

async function ensureLM(tier, { tierKey = null, id = null, onStatus = null, signal = null } = {}) {
  if (tier.lm) return tier.lm;
  if (signal?.aborted) throw createAbortError();

  const notify = (text) => {
    for (const fn of tier.lmStatusListeners) {
      try { fn(text); } catch { /* ignore listener errors */ }
    }
  };
  if (onStatus) tier.lmStatusListeners.add(onStatus);

  const onSignalAbort = () => {
    if (tier.lmController) tier.lmController.abort();
  };
  if (signal) signal.addEventListener("abort", onSignalAbort, { once: true });

  try {
    if (!tier.lmPromise) {
      const lmController = new AbortController();
      tier.lmController = lmController;
      tier.lmError = null;
      const fallbackTotal = (tier.meta.lm_size_mb || 29) * 1e6;
      notify("Downloading language model…");
      tier.lmPromise = loadLM(tier.lmUrl, {
        signal: lmController.signal,
        cacheVersion: tier.meta.lm_version || tier.cacheVersion,
        fallbackTotal,
        onProgress: (got, total, info) => {
          if (info && info.fromCache) {
            notify("Loading cached language model…");
          } else {
            notify(`Downloading language model… ${(got / 1e6).toFixed(0)}${total ? " / " + (total / 1e6).toFixed(0) : ""} MB`);
          }
        },
      })
        .then((lm) => {
          tier.lm = lm;
          tier.lmError = null;
          tier.lmController = null;
          notify("Language model ready");
          if (typeof self !== "undefined" && typeof self.postMessage === "function") {
            self.postMessage({ type: "lm-status", id, tierKey: tierKey || tier.tierKey, ok: true, lmUrl: tier.lmUrl, error: null });
          }
          return lm;
        })
        .catch((e) => {
          tier.lmPromise = null;
          tier.lmController = null;
          if (isAbortError(e)) {
            tier.lmError = null;
            if (typeof self !== "undefined" && typeof self.postMessage === "function") {
              self.postMessage({ type: "lm-status", id, tierKey: tierKey || tier.tierKey, ok: false, aborted: true, lmUrl: tier.lmUrl, error: "Download cancelled" });
            }
            throw e;
          }
          tier.lmError = e;
          const errMsg = String(e && e.message ? e.message : e);
          console.error(`Language model load failed (${tier.lmUrl}):`, e);
          notify(`LM load failed (${errMsg}) — greedy fallback`);
          if (typeof self !== "undefined" && typeof self.postMessage === "function") {
            self.postMessage({ type: "lm-status", id, tierKey: tierKey || tier.tierKey, ok: false, lmUrl: tier.lmUrl, error: errMsg });
          }
          return null;
        });
    }
    const lm = await tier.lmPromise;
    if (signal?.aborted) throw createAbortError();
    return lm;
  } finally {
    if (onStatus) tier.lmStatusListeners.delete(onStatus);
    if (signal) signal.removeEventListener("abort", onSignalAbort);
  }
}

async function loadTier({ id, tierKey, baseUrl, pageBase, loadLm = false, preferGguf = false }, signal = null) {
  if (tiers.has(tierKey)) {
    const t = tiers.get(tierKey);
    if (loadLm && !t.lm) {
      await ensureLM(t, { tierKey, id, onStatus: (m) => postStatus(id, m), signal });
    }
    return {
      meta: t.meta,
      hasStreaming: Boolean(t.ggufSession || t.streamSession || t.meta.stream_onnx),
      backend: t.ggufSession ? "gguf-wasm" : "onnx-wasm",
      lmUrl: t.lmUrl,
      lmReady: Boolean(t.lm),
      lmError: t.lmError ? String(t.lmError.message || t.lmError) : null,
    };
  }
  let wasmPromise = preferGguf ? null : prefetchWasmBinary();
  const shrotaWasmPromise = preferGguf ? preloadShrotaWasm().catch(() => null) : null;
  postStatus(id, "Loading tokenizer…");
  const [meta, tok] = await Promise.all([
    fetch(new URL("meta.json", baseUrl).href, signal ? { signal } : undefined)
      .then((r) => (r.ok ? r.json() : {}))
      .catch((err) => {
        if (signal?.aborted || isAbortError(err)) throw createAbortError();
        return {};
      }),
    fetchJson(new URL("tokenizer.json", baseUrl).href, signal),
  ]);
  if (signal?.aborted) throw createAbortError();
  const pieces = tok.pieces;
  const V = pieces.length;

  const lmUrl = meta.lm_url
    ? new URL(meta.lm_url, pageBase).href
    : new URL("lm.json.gz", baseUrl).href;
  const cacheVersion = deriveCacheVersion(meta);
  const tier = {
    tierKey,
    meta,
    cacheVersion,
    baseUrl,
    pieces,
    V,
    cmvn: null,
    session: null,
    ggufSession: null,
    streamSession: null,
    streamCfg: null,
    streamPromise: null,
    streamError: null,
    aedSession: null,
    aedGgufSession: null,
    aedPromise: null,
    aedError: null,
    lm: null,
    lmError: null,
    lmUrl,
    lmPromise: null,
    lmController: null,
    lmStatusListeners: new Set(),
  };

  // GGUF-first unified path (serves BOTH offline AND stateful streaming from one file, skipping ORT CDN!)
  let loadedGguf = false;
  if (preferGguf && meta.gguf_file) {
    try {
      const ggufTotal = (meta.gguf_size_mb || meta.size_mb || 0) * 1e6;
      const [featCfg, ggufBytes] = await Promise.all([
        fetchJson(new URL("cmvn.json", baseUrl).href, signal),
        fetchParts(baseUrl, [meta.gguf_file], ggufTotal, (m) => postStatus(id, m), PART_CONCURRENCY, { signal, cacheVersion }),
      ]);
      if (signal?.aborted) throw createAbortError();
      tier.cmvn = featCfg;
      postStatus(id, "Starting model (GGUF SIMD)…");
      if (shrotaWasmPromise) await shrotaWasmPromise;
      tier.ggufSession = await createShrotaConformerSession(ggufBytes);
      if (signal?.aborted) {
        tier.ggufSession.release();
        tier.ggufSession = null;
        throw createAbortError();
      }
      tier.streamCfg = resolveStreamCfg(meta, null);
      loadedGguf = true;
    } catch (e) {
      if (signal?.aborted || isAbortError(e)) throw createAbortError();
      console.warn(`Shrota GGUF load failed (${meta.gguf_file}), falling back to ONNX:`, e);
      tier.ggufSession?.release();
      tier.ggufSession = null;
    }
  }

  if (!loadedGguf) {
    if (!wasmPromise) wasmPromise = prefetchWasmBinary();
    const parts = meta.parts || ["model.int8.onnx"];
    const totalBytes = (meta.size_mb || 0) * 1e6;
    const [featCfg, all] = await Promise.all([
      tier.cmvn ? Promise.resolve(tier.cmvn) : fetchJson(new URL("cmvn.json", baseUrl).href, signal),
      fetchParts(baseUrl, parts, totalBytes, (m) => postStatus(id, m), PART_CONCURRENCY, { signal, cacheVersion }),
    ]);
    if (signal?.aborted) throw createAbortError();
    tier.cmvn = featCfg;

    postStatus(id, "Starting model (int8)…");
    const wasmBinary = await wasmPromise;
    if (signal?.aborted) throw createAbortError();
    const usedPrefetchedWasm = Boolean(!wasmRuntimeInitialized && wasmBinary);
    if (usedPrefetchedWasm) {
      ort.env.wasm.wasmBinary = wasmBinary;
    }
    try {
      tier.session = await ort.InferenceSession.create(all, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      wasmRuntimeInitialized = true;
      wasmBinaryPromise = null;
    } finally {
      if (usedPrefetchedWasm) {
        ort.env.wasm.wasmBinary = undefined;
      }
    }
    if (signal?.aborted) {
      await tier.session.release();
      throw createAbortError();
    }
  }

  tiers.set(tierKey, tier);
  if (loadLm) {
    await ensureLM(tier, { tierKey, id, onStatus: (m) => postStatus(id, m), signal });
  }
  postStatus(id, "Ready");
  return {
    meta,
    hasStreaming: Boolean(tier.ggufSession || tier.streamSession || meta.stream_onnx),
    backend: tier.ggufSession ? "gguf-wasm" : "onnx-wasm",
    lmUrl,
    lmReady: Boolean(tier.lm),
    lmError: tier.lmError ? String(tier.lmError.message || tier.lmError) : null,
  };
}

async function ensureStreamSession(tier, id) {
  if (tier.streamSession) return tier.streamSession;
  if (!tier.meta || !tier.meta.stream_onnx) return null;
  if (tier.streamPromise) return tier.streamPromise;

  tier.streamPromise = (async () => {
    try {
      const sParts = Array.isArray(tier.meta.stream_onnx) ? tier.meta.stream_onnx : [tier.meta.stream_onnx];
      const sBytes = await fetchParts(
        tier.baseUrl,
        sParts,
        (tier.meta.stream_size_mb || 0) * 1e6,
        (m) => postStatus(id, m.replace("acoustic", "streaming")),
        PART_CONCURRENCY,
        { cacheVersion: tier.cacheVersion }
      );
      postStatus(id, "Starting streaming model…");
      tier.streamSession = await ort.InferenceSession.create(sBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      tier.streamCfg = resolveStreamCfg(tier.meta, tier.streamSession);
      tier.streamError = null;
      postStatus(id, "Streaming model ready");
      return tier.streamSession;
    } catch (e) {
      console.warn("Streaming ONNX load failed; falling back to sliding-window mode:", e);
      tier.streamSession = null;
      tier.streamCfg = null;
      tier.streamError = e;
      postStatus(id, "Streaming model unavailable — using sliding-window fallback");
      return null;
    } finally {
      tier.streamPromise = null;
    }
  })();

  return tier.streamPromise;
}

async function ensureAedSession(tier, onStatus = null, signal = null) {
  if (tier.aedGgufSession) return tier.aedGgufSession;
  if (tier.aedSession) return tier.aedSession;
  if (!tier.meta || (!tier.meta.aed_gguf && !tier.meta.aed_onnx)) return null;
  if (tier.aedPromise) return tier.aedPromise;

  tier.aedPromise = (async () => {
    try {
      if (tier.ggufSession && tier.meta.aed_gguf) {
        try {
          const aBytes = await fetchParts(
            tier.baseUrl,
            [tier.meta.aed_gguf],
            (tier.meta.aed_gguf_size_mb || tier.meta.aed_size_mb || 0) * 1e6,
            (m) => { if (onStatus) onStatus(m.replace("acoustic", "rescorer")); },
            PART_CONCURRENCY,
            { signal, cacheVersion: tier.cacheVersion }
          );
          if (signal?.aborted) throw createAbortError();
          if (onStatus) onStatus("Starting rescorer (GGUF SIMD)…");
          tier.aedGgufSession = await createShrotaAedSession(aBytes);
          tier.aedError = null;
          return tier.aedGgufSession;
        } catch (ge) {
          if (signal?.aborted || isAbortError(ge)) throw createAbortError();
          console.warn("Rescorer GGUF load failed; falling back to ONNX:", ge);
          tier.aedGgufSession?.release();
          tier.aedGgufSession = null;
        }
      }
      if (!tier.meta.aed_onnx) return null;
      const wasmPromise = !wasmRuntimeInitialized ? prefetchWasmBinary() : null;
      const aParts = Array.isArray(tier.meta.aed_onnx) ? tier.meta.aed_onnx : [tier.meta.aed_onnx];
      const aBytes = await fetchParts(
        tier.baseUrl,
        aParts,
        (tier.meta.aed_size_mb || 0) * 1e6,
        (m) => { if (onStatus) onStatus(m.replace("acoustic", "rescorer")); },
        PART_CONCURRENCY,
        { signal, cacheVersion: tier.cacheVersion }
      );
      if (signal?.aborted) throw createAbortError();
      if (onStatus) onStatus("Starting rescorer…");
      const wasmBinary = wasmPromise ? await wasmPromise : null;
      if (signal?.aborted) throw createAbortError();
      const usedPrefetchedWasm = Boolean(!wasmRuntimeInitialized && wasmBinary);
      if (usedPrefetchedWasm) {
        ort.env.wasm.wasmBinary = wasmBinary;
      }
      try {
        tier.aedSession = await ort.InferenceSession.create(aBytes, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        wasmRuntimeInitialized = true;
        wasmBinaryPromise = null;
      } finally {
        if (usedPrefetchedWasm) {
          ort.env.wasm.wasmBinary = undefined;
        }
      }
      if (signal?.aborted) {
        await tier.aedSession.release();
        tier.aedSession = null;
        throw createAbortError();
      }
      tier.aedError = null;
      return tier.aedSession;
    } catch (e) {
      if (signal?.aborted || isAbortError(e)) throw createAbortError();
      console.warn("Rescorer ONNX load failed; using CTC+LM only:", e);
      tier.aedSession = null;
      tier.aedError = e;
      return null;
    } finally {
      tier.aedPromise = null;
    }
  })();

  return tier.aedPromise;
}

async function rescoreWithAed(tier, encHidden, hyps, lambdaAed = 0.35) {
  if ((!tier.aedGgufSession && !tier.aedSession) || !encHidden || !hyps || hyps.length <= 1) {
    return hyps && hyps.length ? hyps[0].text : "";
  }
  const N = hyps.length;
  const maxTok = (tier.meta.aed_max_len || 512) - 1;
  let maxL = 0;
  for (let i = 0; i < N; i++) {
    const l = Math.min(hyps[i].ids.length, maxTok);
    if (l > maxL) maxL = l;
  }
  const S = maxL + 1;
  let aedScores;
  if (tier.aedGgufSession) {
    const ysIn = new Int32Array(N * S);
    const ysMask = new Float32Array(N * S);
    ysIn.fill(tier.V + 2);
    for (let i = 0; i < N; i++) {
      const off = i * S;
      ysIn[off] = tier.V;
      ysMask[off] = 1.0;
      const ids = hyps[i].ids;
      const l = Math.min(ids.length, maxTok);
      for (let j = 0; j < l; j++) {
        ysIn[off + 1 + j] = ids[j];
        ysMask[off + 1 + j] = 1.0;
      }
    }
    aedScores = tier.aedGgufSession.scoreAed(encHidden.data, encHidden.dims[1], ysIn, ysMask, N, S);
  } else {
    const bosId = BigInt(tier.V);
    const padId = BigInt(tier.V + 2);
    const ysIn = new BigInt64Array(N * S);
    const ysMask = new Float32Array(N * S);
    ysIn.fill(padId);
    for (let i = 0; i < N; i++) {
      const off = i * S;
      ysIn[off] = bosId;
      ysMask[off] = 1.0;
      const ids = hyps[i].ids;
      const l = Math.min(ids.length, maxTok);
      for (let j = 0; j < l; j++) {
        ysIn[off + 1 + j] = BigInt(ids[j]);
        ysMask[off + 1 + j] = 1.0;
      }
    }
    let encTensor;
    if (encHidden instanceof ort.Tensor) {
      encTensor = encHidden;
    } else {
      if (
        !encHidden.data ||
        (!ArrayBuffer.isView(encHidden.data) && !Array.isArray(encHidden.data)) ||
        !Array.isArray(encHidden.dims) ||
        encHidden.dims.length === 0
      ) {
        throw new Error('Invalid enc_hidden tensor for ONNX AED rescorer: expected { data, dims }');
      }
      const encData = encHidden.data instanceof Float32Array
        ? encHidden.data
        : new Float32Array(encHidden.data);
      encTensor = new ort.Tensor("float32", encData, encHidden.dims);
    }
    const out = await tier.aedSession.run({
      enc_hidden: encTensor,
      ys_in: new ort.Tensor("int64", ysIn, [N, S]),
      ys_mask: new ort.Tensor("float32", ysMask, [N, S]),
    });
    aedScores = out.scores.data;
  }
  let bestIdx = 0;
  let bestScore = -Infinity;
  for (let i = 0; i < N; i++) {
    const combined = hyps[i].score + lambdaAed * aedScores[i];
    if (combined > bestScore) {
      bestScore = combined;
      bestIdx = i;
    }
  }
  return hyps[bestIdx].text;
}

async function runOfflineLogp(tier, wave) {
  const { data, frames } = logMel(wave, tier.cmvn);
  if (frames < 8) return { lp: new Float32Array(0), T: 0, encHidden: null };
  if (tier.ggufSession) {
    return tier.ggufSession.runOffline(data, frames);
  }
  const out = await tier.session.run({ feats: new ort.Tensor("float32", data, [1, frames, N_MELS]) });
  const t = out.logp;
  return { lp: t.data, T: t.dims[1], encHidden: out.enc_hidden ?? null };
}

function segments(wave) {
  const max = MAX_SEG * SAMPLE_RATE;
  if (wave.length <= max) return [[0, wave.length]];
  const segs = [];
  let start = 0;
  while (wave.length - start > max) {
    const lo = start + Math.floor(0.6 * max);
    const hi = start + max;
    const win = 3200;
    let best = hi;
    let be = Infinity;
    for (let p = lo; p + win < hi; p += 800) {
      let e = 0;
      for (let i = p; i < p + win; i += 4) e += wave[i] * wave[i];
      if (e < be) {
        be = e;
        best = p + (win >> 1);
      }
    }
    segs.push([start, best]);
    start = best;
  }
  segs.push([start, wave.length]);
  return segs;
}

async function transcribeTier(tier, wave, { mode = "beam", alpha = tier.meta.alpha ?? 0.25, beta = tier.meta.beta ?? 2.0 } = {}, onProgress = null, signal = null, prepared = null) {
  const t0 = performance.now();
  if (signal?.aborted) throw createAbortError();
  if (mode === "beam") {
    const loads = [];
    if (!tier.lm) loads.push(ensureLM(tier, { onStatus: onProgress, signal }));
    if ((tier.meta?.aed_gguf || tier.meta?.aed_onnx) && !tier.aedGgufSession && !tier.aedSession && !tier.aedError) {
      loads.push(ensureAedSession(tier, onProgress, signal));
    }
    if (loads.length) {
      await Promise.all(loads);
      if (signal?.aborted) throw createAbortError();
      if (onProgress && tier.lm) onProgress("Transcribing…");
    }
  }
  const useLM = mode === "beam" && tier.lm;
  const useAed = Boolean(useLM && (tier.aedGgufSession || tier.aedSession));
  const aedLambda = tier.meta?.aed_lambda ?? 0.35;
  const aedNbest = tier.meta?.aed_nbest ?? 8;
  if (mode === "beam" && !useLM && tier.lmError) {
    console.error(`Beam+LM requested but LM unavailable (${tier.lmUrl}):`, tier.lmError);
  }
  const parts = [];
  const segs = segments(wave);
  for (let i = 0; i < segs.length; i++) {
    if (signal?.aborted) throw createAbortError();
    const [a, b] = segs[i];
    if (onProgress && segs.length > 1) onProgress(`Transcribing part ${i + 1} of ${segs.length}…`);
    const { lp, T, encHidden } = prepared?.parts[i] ?? await runOfflineLogp(tier, wave.subarray(a, b));
    if (T) {
      if (useAed && encHidden) {
        const hyps = beamSearchNBest(lp, T, tier.V, tier.pieces, tier.lm, { alpha, beta, nbest: aedNbest });
        parts.push(await rescoreWithAed(tier, encHidden, hyps, aedLambda));
      } else {
        parts.push(
          useLM
            ? beamSearch(lp, T, tier.V, tier.pieces, tier.lm, { alpha, beta })
            : greedy(lp, T, tier.V, tier.pieces, { postprocess: true })
        );
      }
    }
  }
  const deva = parts.join(" ").replace(/\s+/g, " ").trim();
  return {
    devanagari: deva,
    romanized: { standard: rom.standard.text(deva), casual: rom.casual.text(deva) },
    ms: performance.now() - t0 + (prepared?.ms ?? 0),
    audioSec: wave.length / SAMPLE_RATE,
    mode: useAed ? "beam+LM+rescorer" : (useLM ? "beam+LM" : "greedy"),
    lmError: tier.lmError ? String(tier.lmError.message || tier.lmError) : null,
  };
}

function initStreamCaches(cfg) {
  const dh = cfg.d_model / cfg.n_heads;
  const lMax = cfg.max_cache_len;
  const km1 = cfg.conv_kernel - 1;
  return {
    offset: new ort.Tensor("int64", BigInt64Array.from([0n]), [1]),
    cache_k: new ort.Tensor("float32", new Float32Array(cfg.n_layers * cfg.n_heads * lMax * dh), [cfg.n_layers, 1, cfg.n_heads, lMax, dh]),
    cache_v: new ort.Tensor("float32", new Float32Array(cfg.n_layers * cfg.n_heads * lMax * dh), [cfg.n_layers, 1, cfg.n_heads, lMax, dh]),
    cache_conv: new ort.Tensor("float32", new Float32Array(cfg.n_layers * cfg.d_model * km1), [cfg.n_layers, 1, cfg.d_model, km1]),
    cache_sub1: new ort.Tensor("float32", new Float32Array(cfg.n_mels), [1, cfg.n_mels, 1]),
    cache_sub2: new ort.Tensor("float32", new Float32Array(cfg.d_model), [1, cfg.d_model, 1]),
  };
}

function concatTail(chunks, totalSamples, maxSamples) {
  const take = Math.min(totalSamples, maxSamples);
  const out = new Float32Array(take);
  let need = take;
  let dst = take;
  for (let i = chunks.length - 1; i >= 0 && need > 0; i--) {
    const c = chunks[i];
    if (c.length <= need) {
      dst -= c.length;
      out.set(c, dst);
      need -= c.length;
    } else {
      const start = c.length - need;
      out.set(c.subarray(start), 0);
      need = 0;
    }
  }
  return out;
}

// Once more than MAX_SEG seconds are available, future audio cannot change
// the first split. Keep its scores so the decoder can still be chosen at Stop.
async function prepareRecording(st) {
  const prepared = st.prepared;
  const start = performance.now();
  try {
    const tail = concatTail(st.recorded, st.totalSamples, st.totalSamples - prepared.samples);
    for (const [a, b] of segments(tail)) {
      if (b === tail.length || st.stopping) break;
      const { pcm } = enhanceWave(tail.subarray(a, b), { enabled: st.whisperBoost });
      const scores = await runOfflineLogp(st.tier, pcm);
      prepared.parts.push(scores);
      prepared.samples += b - a;
    }
  } catch (error) {
    // PCM is retained. Retry the unfinished segment during finalization.
    prepared.failed = true;
    console.warn("Deferring remaining inference until Stop:", error);
  } finally {
    prepared.ms += performance.now() - start;
  }
}

function sliceRecorded(chunks, startSample, endSample) {
  const s = Math.max(0, startSample);
  const e = Math.max(s, endSample);
  const len = e - s;
  const out = new Float32Array(len);
  if (len === 0) return out;
  let pos = 0;
  let dst = 0;
  for (let i = 0; i < chunks.length && dst < len; i++) {
    const c = chunks[i];
    const cEnd = pos + c.length;
    if (cEnd > s && pos < e) {
      const from = Math.max(0, s - pos);
      const to = Math.min(c.length, e - pos);
      out.set(c.subarray(from, to), dst);
      dst += to - from;
    }
    pos = cEnd;
  }
  return dst === len ? out : out.subarray(0, dst);
}

function findLowEnergySplit(wave, minOffset, maxOffset) {
  const hi = Math.min(wave.length, maxOffset);
  const lo = Math.max(0, Math.min(minOffset, hi));
  const win = 3200; // 200 ms at 16 kHz
  if (hi - lo <= win) return hi;
  let best = hi;
  let bestEnergy = Infinity;
  for (let p = lo; p + win <= hi; p += 800) {
    let e = 0;
    for (let i = p; i < p + win; i += 4) e += wave[i] * wave[i];
    if (e < bestEnergy) {
      bestEnergy = e;
      best = p + (win >> 1);
    }
  }
  return best;
}

function concatAll(chunks, totalSamples) {
  const out = new Float32Array(totalSamples);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

async function rescoreStreamSegment(st, seg, { signal = null, onStatus = null } = {}) {
  const T = seg.frames;
  if (!T) return { text: "", usedLM: false, usedAed: false, ms: 0 };
  const t0 = performance.now();
  const loads = [];
  if (!st.tier.lm && !st.tier.lmError) loads.push(ensureLM(st.tier, { onStatus, signal }));
  if ((st.tier.meta?.aed_gguf || st.tier.meta?.aed_onnx) && !st.tier.aedGgufSession && !st.tier.aedSession && !st.tier.aedError) {
    loads.push(ensureAedSession(st.tier, onStatus, signal));
  }
  if (loads.length) {
    await Promise.all(loads);
    if (signal?.aborted) throw createAbortError();
  }
  const useLM = Boolean(st.tier.lm);
  const useAed = Boolean(useLM && (st.tier.aedGgufSession || st.tier.aedSession) && seg.encHiddenChunks.length > 0 && seg.dModel > 0);
  const alpha = st.tier.meta.alpha ?? 0.25;
  const beta = st.tier.meta.beta ?? 2.0;
  const aedLambda = st.tier.meta?.aed_lambda ?? 0.35;
  const aedNbest = st.tier.meta?.aed_nbest ?? 8;
  const fullLp = concatAll(seg.lpChunks, T * st.tier.V);
  seg.lpChunks = [];
  let encData = null;
  if (useAed) {
    encData = concatAll(seg.encHiddenChunks, T * seg.dModel);
  }
  seg.encHiddenChunks = [];
  let text = "";
  if (useAed && encData) {
    const encHidden = { data: encData, dims: [1, T, seg.dModel] };
    const hyps = beamSearchNBest(fullLp, T, st.tier.V, st.tier.pieces, st.tier.lm, { alpha, beta, nbest: aedNbest });
    text = await rescoreWithAed(st.tier, encHidden, hyps, aedLambda);
  } else if (useLM) {
    text = beamSearch(fullLp, T, st.tier.V, st.tier.pieces, st.tier.lm, { alpha, beta });
  } else {
    text = greedy(fullLp, T, st.tier.V, st.tier.pieces, { postprocess: true });
  }
  return { text, usedLM: useLM, usedAed: Boolean(useAed && encData), ms: performance.now() - t0 };
}

async function sealStreamSegment(st) {
  if (st.streamTotalFrames <= 0) return;
  if (st.streamRescorePromise) {
    await st.streamRescorePromise;
  }
  const seg = {
    lpChunks: st.streamLpChunks,
    encHiddenChunks: st.streamEncHiddenChunks,
    frames: st.streamTotalFrames,
    dModel: st.streamEncDModel,
  };
  st.streamLpChunks = [];
  st.streamEncHiddenChunks = [];
  st.streamTotalFrames = 0;
  st.streamBlankRun = 0;
  st.streamHasSpeech = false;
  st.streamPendingFrames = seg.frames;
  const retainedNow = st.streamTotalFrames + st.streamPendingFrames;
  if (retainedNow > st.streamPeakFrames) st.streamPeakFrames = retainedNow;

  let promise;
  promise = (async () => {
    // Yield cleanly so incoming AudioWorklet chunks can enqueue without blocking.
    await new Promise((r) => setTimeout(r, 0));
    if (st.skipStreamRescore) {
      seg.lpChunks = [];
      seg.encHiddenChunks = [];
      st.streamPendingFrames = 0;
      return;
    }
    try {
      const res = await rescoreStreamSegment(st, seg);
      if (res.text) st.streamCommittedTexts.push(res.text);
      st.streamRescoreMs += res.ms;
      st.streamRescoreUsedLM = st.streamRescoreUsedLM || res.usedLM;
      st.streamRescoreUsedAed = st.streamRescoreUsedAed || res.usedAed;
      st.streamSegmentsRescored += 1;
    } catch (err) {
      console.warn("Streaming segment rescore error:", err);
      st.streamRescoreError = st.streamRescoreError || String(err?.message || err);
    } finally {
      seg.lpChunks = [];
      seg.encHiddenChunks = [];
      st.streamPendingFrames = 0;
      if (st.streamRescorePromise === promise) st.streamRescorePromise = null;
    }
  })();
  st.streamRescorePromise = promise;
}

async function processStatefulChunk(st, pcm, isFinal) {
  let seg = pcm;
  if (isFinal && seg.length > 0) {
    const rem = seg.length % SUB_SAMPLES;
    if (rem !== 0) {
      const padded = new Float32Array(seg.length + (SUB_SAMPLES - rem));
      padded.set(seg, 0);
      seg = padded;
    }
  }
  if (!seg || seg.length === 0) return;

  const t0 = performance.now();
  const { data, frames } = st.mel.process(seg);
  if (frames < 4) return;
  const usable = frames - (frames % 4);
  const melInput = usable === frames ? data : data.subarray(0, usable * N_MELS);
  let lp;
  let T;
  let encHidden = null;
  if (st.tier.ggufSession) {
    const res = st.tier.ggufSession.streamStep(melInput, usable);
    lp = res.lp;
    T = res.T;
    encHidden = res.encHidden ?? null;
  } else {
    const feeds = {
      feats: new ort.Tensor("float32", melInput, [1, usable, N_MELS]),
      ...st.caches,
    };
    const out = await st.tier.streamSession.run(feeds);
    st.caches = {
      offset: out.new_offset,
      cache_k: out.new_cache_k,
      cache_v: out.new_cache_v,
      cache_conv: out.new_cache_conv,
      cache_sub1: out.new_cache_sub1,
      cache_sub2: out.new_cache_sub2,
    };
    lp = out.logp.data;
    T = out.logp.dims[1];
    encHidden = out.enc_hidden ?? null;
  }
  const V = st.tier.V;
  const argmaxIds = st.retainStreamTensors && T > 0 ? new Int32Array(T) : null;
  for (let t = 0; t < T; t++) {
    let bi = 0;
    let bv = -Infinity;
    const o = t * V;
    for (let v = 0; v < V; v++) {
      if (lp[o + v] > bv) {
        bv = lp[o + v];
        bi = v;
      }
    }
    if (argmaxIds) argmaxIds[t] = bi;
    if (bi !== st.prevTok && bi !== 0) st.emittedIds.push(bi);
    st.prevTok = bi;
  }
  if (st.retainStreamTensors && T > 0) {
    const hasEnc = Boolean(encHidden && encHidden.data);
    const encDModel = hasEnc
      ? (encHidden.dims?.[2] || st.tier.ggufSession?.dModel || st.tier.streamCfg?.d_model || st.streamEncDModel)
      : st.streamEncDModel;
    if (hasEnc && encDModel) st.streamEncDModel = encDModel;
    let offset = 0;
    while (offset < T) {
      const room = MAX_STREAM_SEG_FRAMES - st.streamTotalFrames;
      if (room <= 0) {
        await sealStreamSegment(st);
        continue;
      }
      const take = Math.min(T - offset, room);
      const fullSlice = offset === 0 && take === T;
      const lpCopy = fullSlice
        ? (lp.slice ? lp.slice() : new Float32Array(lp))
        : (lp.slice ? lp.slice(offset * V, (offset + take) * V) : Float32Array.from(lp.subarray(offset * V, (offset + take) * V)));
      st.streamLpChunks.push(lpCopy);
      if (hasEnc && encDModel > 0) {
        const encData = encHidden.data;
        const encCopy = fullSlice
          ? (encData.slice ? encData.slice() : new Float32Array(encData))
          : (encData.slice ? encData.slice(offset * encDModel, (offset + take) * encDModel) : Float32Array.from(encData.subarray(offset * encDModel, (offset + take) * encDModel)));
        st.streamEncHiddenChunks.push(encCopy);
      }
      st.streamTotalFrames += take;
      const retainedNow = st.streamTotalFrames + st.streamPendingFrames;
      if (retainedNow > st.streamPeakFrames) st.streamPeakFrames = retainedNow;
      for (let t = offset; t < offset + take; t++) {
        if (argmaxIds[t] === 0) {
          st.streamBlankRun++;
        } else {
          st.streamBlankRun = 0;
          st.streamHasSpeech = true;
        }
      }
      offset += take;
      const hitMaxCap = st.streamTotalFrames >= MAX_STREAM_SEG_FRAMES;
      const hitSilencePause =
        st.streamHasSpeech &&
        st.streamTotalFrames >= MIN_STREAM_SEG_FRAMES &&
        st.streamBlankRun >= STREAM_BLANK_PAUSE_FRAMES;
      if (hitMaxCap || hitSilencePause) {
        await sealStreamSegment(st);
      }
    }
  }

  const chunkMs = performance.now() - t0;
  st.chunkLatenciesMs.push(chunkMs);
  const deva = postprocessBoundaries(piecesToText(st.emittedIds, st.tier.pieces));
  st.lastDeva = deva;
  if (!st.stopping) {
    self.postMessage({
      type: "partial",
      devanagari: deva,
      romanized: { standard: rom.standard.text(deva), casual: rom.casual.text(deva) },
      audioSec: st.totalSamples / SAMPLE_RATE,
      chunkMs,
      streamingMode: "stateful",
    });
  }
}

async function maybeRunSlidingWindow(st, { force = false } = {}) {
  if (st.stopping || st.evalRunning) return;
  if (st.totalSamples < SAMPLE_RATE * 0.8) return;
  const now = performance.now();
  if (!force && now - st.lastEvalAt < 900) return;

  st.evalRunning = true;
  st.lastEvalAt = now;
  try {
    const t0 = performance.now();
    const maxWinSamples = Math.floor(SAMPLE_RATE * st.windowSec);
    const commitThreshold = Math.floor(maxWinSamples * 0.85);
    const minCommitSamples = Math.floor(maxWinSamples * 0.5);

    while (!st.stopping && st.totalSamples - st.committedSamples > commitThreshold) {
      const segEnd = Math.min(st.totalSamples, st.committedSamples + commitThreshold);
      const candidate = sliceRecorded(st.recorded, st.committedSamples, segEnd);
      const splitOffset = findLowEnergySplit(candidate, minCommitSamples, candidate.length);
      const commitWave = candidate.subarray(0, splitOffset);
      const { lp, T } = await runOfflineLogp(st.tier, enhanceWave(commitWave, { enabled: st.whisperBoost }).pcm);
      if (T) {
        const pieceText = greedy(lp, T, st.tier.V, st.tier.pieces, { postprocess: true });
        if (pieceText) st.committedTexts.push(pieceText);
      }
      st.committedSamples += splitOffset;
    }

    if (st.stopping) return;

    let tailText = "";
    const activeSamples = st.totalSamples - st.committedSamples;
    if (activeSamples >= SAMPLE_RATE * 0.4) {
      const activeWin = sliceRecorded(st.recorded, st.committedSamples, st.totalSamples);
      const { lp, T } = await runOfflineLogp(st.tier, enhanceWave(activeWin, { enabled: st.whisperBoost }).pcm);
      if (T) {
        tailText = greedy(lp, T, st.tier.V, st.tier.pieces, { postprocess: true });
      }
    }

    const chunkMs = performance.now() - t0;
    st.chunkLatenciesMs.push(chunkMs);
    if (!st.stopping) {
      const deva = [...st.committedTexts, tailText].filter(Boolean).join(" ").replace(/\s+/g, " ").trim();
      st.lastDeva = deva;
      self.postMessage({
        type: "partial",
        devanagari: deva,
        romanized: { standard: rom.standard.text(deva), casual: rom.casual.text(deva) },
        audioSec: st.totalSamples / SAMPLE_RATE,
        chunkMs,
        streamingMode: "sliding-window",
      });
    }
  } catch (e) {
    console.warn("Sliding-window worker error:", e);
  } finally {
    st.evalRunning = false;
  }
}

// Callers may supply arbitrary PCM packet sizes. Only advance the mel history
// for complete model chunks, padding the last residual once at end of input.
async function feedStateful(st, pcm, final) {
  for (let i = 0; i < pcm.length;) {
    const n = Math.min(st.buffer.length - st.used, pcm.length - i);
    st.buffer.set(pcm.subarray(i, i + n), st.used);
    i += n;
    st.used += n;
    if (st.used === st.buffer.length) {
      await processStatefulChunk(st, st.buffer, false);
      st.used = 0;
    }
  }
  if (final && st.used) {
    await processStatefulChunk(st, st.buffer.subarray(0, st.used), true);
    st.used = 0;
  }
}

async function drainQueue(st) {
  if (st.processing) return;
  st.processing = true;
  try {
    while (st.queue.length > 0) {
      const item = st.queue.shift();
      if (item.pcm && item.pcm.length > 0) {
        st.recorded.push(item.pcm);
        st.totalSamples += item.pcm.length;
      }
      if (st.recordOnly) {
        if (!st.stopping && !st.prepared.failed && st.totalSamples - st.prepared.samples > MAX_SEG * SAMPLE_RATE) {
          await prepareRecording(st);
        }
      } else if (st.stateful) {
        if (!st.inferenceError) {
          try {
            await feedStateful(st, st.agc.process(item.pcm), item.finalChunk);
          } catch (error) {
            st.inferenceError = String(error?.message || error);
            self.postMessage({ type: "stream-error", error: st.inferenceError });
          }
        }
      } else if (!item.finalChunk) {
        maybeRunSlidingWindow(st);
      }
    }
  } finally {
    st.processing = false;
    if (st.drainResolve && st.queue.length === 0) {
      st.drainResolve();
      st.drainResolve = null;
    }
  }
}

function enqueueAudioChunk(st, pcm, finalChunk = false) {
  if (!st || st.finalReceived) return;
  // Receipt and inference completion are separate. Slow inference must never
  // trip the capture timeout once the final packet has arrived.
  if (finalChunk) {
    st.finalReceived = true;
    st.finalResolve?.();
  }
  const arr = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || 0);
  st.queue.push({ pcm: arr, finalChunk: Boolean(finalChunk) });
  drainQueue(st);
}

async function startStream({ id, tierKey, useStreaming = true, livePreview = true, whisperBoost = false, retainStreamTensors = false }, port) {
  const tier = tiers.get(tierKey);
  if (!tier) throw new Error(`Tier ${tierKey} is not loaded`);
  if (activeStream) throw new Error("Recording already active");
  // Without live captions, use the offline model as each segment becomes final.
  const recordOnly = livePreview === false;
  if (!recordOnly && useStreaming !== false && !tier.ggufSession && !tier.streamSession && tier.meta && tier.meta.stream_onnx) {
    await ensureStreamSession(tier, id);
  }
  if (activeStream) throw new Error("Recording already active");
  const stateful = Boolean(!recordOnly && (tier.ggufSession || tier.streamSession) && useStreaming !== false);
  if (stateful && tier.ggufSession) {
    tier.ggufSession.streamReset();
  }
  const st = {
    tier,
    stateful,
    recordOnly,
    whisperBoost: Boolean(whisperBoost),
    retainStreamTensors: Boolean(retainStreamTensors),
    // Only the live captions hear this gain. The recording stays untouched for the final transcript.
    agc: new StreamingWhisperAGC({ enabled: Boolean(whisperBoost) }),
    prepared: recordOnly ? { parts: [], samples: 0, ms: 0, failed: false } : null,
    buffer: stateful ? new Float32Array(tier.streamCfg.chunk_frames * SUB_SAMPLES) : null,
    used: 0,
    inferenceError: null,
    recorded: [],
    totalSamples: 0,
    queue: [],
    processing: false,
    stopping: false,
    finalReceived: false,
    finalResolve: null,
    drainResolve: null,
    evalRunning: false,
    lastEvalAt: 0,
    windowSec: 14,
    committedSamples: 0,
    committedTexts: [],
    chunkLatenciesMs: [],
    droppedFrames: 0,
    lastDeva: "",
    audioPort: port || null,
    mel: stateful ? new StreamingLogMel(tier.cmvn) : null,
    caches: stateful && !tier.ggufSession ? initStreamCaches(tier.streamCfg) : null,
    emittedIds: [],
    prevTok: 0,
    streamLpChunks: [],
    streamEncHiddenChunks: [],
    streamTotalFrames: 0,
    streamEncDModel: 0,
    streamBlankRun: 0,
    streamHasSpeech: false,
    streamCommittedTexts: [],
    streamRescorePromise: null,
    streamRescoreMs: 0,
    streamRescoreUsedLM: false,
    streamRescoreUsedAed: false,
    streamSegmentsRescored: 0,
    streamRescoreError: null,
    streamPendingFrames: 0,
    streamPeakFrames: 0,
    skipStreamRescore: false,
  };
  if (port) {
    port.onmessage = (e) => {
      const m = e.data;
      if (m && m.type === "audio-chunk") enqueueAudioChunk(st, m.pcm, m.finalChunk);
    };
  }
  activeStream = st;
  return { streamingMode: recordOnly ? "record-only" : stateful ? "stateful" : "sliding-window" };
}

async function stopStream({ id = null, mode = "beam", finalize = true, waitFlushMs = 5000 }, signal = null) {
  const st = activeStream;
  if (!st) return { result: null, pcm: new Float32Array(0), stats: null };
  if (st.stopping) throw new Error("Recording already stopping");
  st.stopping = true;
  if (finalize || mode !== "beam") {
    st.skipStreamRescore = true;
  }
  if (!st.audioPort && !st.finalReceived) enqueueAudioChunk(st, new Float32Array(0), true);
  if (!st.finalReceived) {
    await new Promise((resolve) => {
      const timer = setTimeout(resolve, waitFlushMs);
      st.finalResolve = () => { clearTimeout(timer); resolve(); };
    });
    st.finalResolve = null;
    if (!st.finalReceived) st.audioPort.onmessage = null;
  }
  while (st.processing || st.queue.length > 0) {
    await new Promise((resolve) => {
      st.drainResolve = resolve;
      if (!st.processing && st.queue.length === 0) resolve();
    });
  }
  while (st.evalRunning) {
    await new Promise((r) => setTimeout(r, 15));
  }
  if (st.streamRescorePromise) {
    await st.streamRescorePromise;
  }

  if (st.audioPort) {
    st.audioPort.onmessage = null;
    st.audioPort.close();
    st.audioPort = null;
  }
  activeStream = null;
  if (!st.finalReceived) throw new Error("Recording incomplete: timed out waiting for final audio");
  if (st.inferenceError && !finalize) throw new Error(st.inferenceError);

  const recorded = concatAll(st.recorded, st.totalSamples);
  st.recorded = [];
  const fullWave = finalize ? enhanceWave(recorded, { enabled: st.whisperBoost }).pcm : recorded;
  const lats = st.chunkLatenciesMs;
  let result = null;
  if (fullWave.length >= SAMPLE_RATE * 0.4) {
    if (finalize) {
      st.streamLpChunks = [];
      st.streamEncHiddenChunks = [];
      st.streamTotalFrames = 0;
      result = await transcribeTier(st.tier, fullWave, { mode }, (text) => postStatus(id, text), signal, st.prepared);
    } else if (mode === "beam" && st.stateful && st.retainStreamTensors && (st.streamTotalFrames > 0 || st.streamCommittedTexts.length > 0)) {
      let tailText = "";
      let tailUsedLM = false;
      let tailUsedAed = false;
      let tailMs = 0;
      if (st.streamTotalFrames > 0) {
        const tailSeg = {
          lpChunks: st.streamLpChunks,
          encHiddenChunks: st.streamEncHiddenChunks,
          frames: st.streamTotalFrames,
          dModel: st.streamEncDModel,
        };
        st.streamLpChunks = [];
        st.streamEncHiddenChunks = [];
        st.streamTotalFrames = 0;
        const tailRes = await rescoreStreamSegment(st, tailSeg, {
          signal,
          onStatus: (text) => postStatus(id, text),
        });
        tailText = tailRes.text;
        tailUsedLM = tailRes.usedLM;
        tailUsedAed = tailRes.usedAed;
        tailMs = tailRes.ms;
        st.streamSegmentsRescored += 1;
      }
      const useLM = st.streamRescoreUsedLM || tailUsedLM;
      const useAed = st.streamRescoreUsedAed || tailUsedAed;
      const parts = [...st.streamCommittedTexts];
      if (tailText) parts.push(tailText);
      const deva = parts.join(" ").replace(/\s+/g, " ").trim();
      result = {
        devanagari: deva,
        romanized: { standard: rom.standard.text(deva), casual: rom.casual.text(deva) },
        ms: lats.reduce((a, b) => a + b, 0) + st.streamRescoreMs + tailMs,
        audioSec: fullWave.length / SAMPLE_RATE,
        mode: useAed ? "beam+LM+rescorer" : (useLM ? "beam+LM" : "streaming-greedy"),
        lmError: st.tier.lmError ? String(st.tier.lmError.message || st.tier.lmError) : null,
      };
    } else if (mode === "beam" && st.stateful && !st.retainStreamTensors) {
      result = await transcribeTier(st.tier, fullWave, { mode }, (text) => postStatus(id, text), signal, st.prepared);
    } else {
      st.streamLpChunks = [];
      st.streamEncHiddenChunks = [];
      st.streamTotalFrames = 0;
      const deva = st.lastDeva || "";
      result = {
        devanagari: deva,
        romanized: { standard: rom.standard.text(deva), casual: rom.casual.text(deva) },
        ms: lats.reduce((a, b) => a + b, 0),
        audioSec: fullWave.length / SAMPLE_RATE,
        mode: st.stateful ? "streaming-greedy" : "greedy",
        lmError: st.tier.lmError ? String(st.tier.lmError.message || st.tier.lmError) : null,
      };
    }
  } else {
    st.streamLpChunks = [];
    st.streamEncHiddenChunks = [];
    st.streamTotalFrames = 0;
  }
  const stats = {
    inferenceError: st.inferenceError,
    chunks: lats.length,
    avgChunkMs: lats.length ? lats.reduce((a, b) => a + b, 0) / lats.length : 0,
    maxChunkMs: lats.length ? Math.max(...lats) : 0,
    droppedFrames: st.droppedFrames,
    streamingMode: st.recordOnly ? "record-only" : st.stateful ? "stateful" : "sliding-window",
    peakStreamFrames: st.streamPeakFrames,
    streamSegmentsRescored: st.streamSegmentsRescored,
  };
  return { result, pcm: fullWave, stats };
}

export function clearTiers() {
  tiers.clear();
}

export function resetWasmPrefetch() {
  wasmBinaryPromise = null;
  wasmRuntimeInitialized = false;
  ort.env.wasm.wasmBinary = undefined;
}

export async function handleWorkerMessage(e) {
  const msg = e.data;
  if (!msg) return;
  if (msg.type === "audio-chunk") {
    enqueueAudioChunk(activeStream, msg.pcm, msg.finalChunk);
    return;
  }
  if (msg.type === "cancel") {
    if (msg.targetId != null) {
      const ctrl = activeControllers.get(msg.targetId);
      if (ctrl) ctrl.abort();
    }
    if (msg.tierKey) {
      const tier = tiers.get(msg.tierKey);
      if (tier && tier.lmController) tier.lmController.abort();
    }
    return;
  }
  const { id, type } = msg;
  const controller = new AbortController();
  if (id != null) activeControllers.set(id, controller);
  try {
    if (type === "dispose") {
      const tier = tiers.get(msg.tierKey);
      if (tier) {
        if (activeStream?.tier === tier) throw new Error("Stop recording before disposal");
        tiers.delete(msg.tierKey);
        tier.lmController?.abort();
        tier.ggufSession?.release();
        tier.aedGgufSession?.release();
        await Promise.all([tier.session?.release(), tier.streamSession?.release(), tier.aedSession?.release()]);
      }
      self.postMessage({ type: "response", id, ok: true });
    } else if (type === "load") {
      const res = await loadTier(msg, controller.signal);
      self.postMessage({ type: "response", id, ok: true, data: res });
    } else if (type === "load-lm") {
      const tier = tiers.get(msg.tierKey);
      if (!tier) throw new Error(`Tier ${msg.tierKey} is not loaded`);
      const lm = await ensureLM(tier, {
        tierKey: msg.tierKey,
        id,
        onStatus: (text) => postStatus(id, text),
        signal: controller.signal,
      });
      self.postMessage({
        type: "response",
        id,
        ok: true,
        data: {
          lmUrl: tier.lmUrl,
          lmReady: Boolean(lm),
          lmError: tier.lmError ? String(tier.lmError.message || tier.lmError) : null,
        },
      });
    } else if (type === "transcribe") {
      const tier = tiers.get(msg.tierKey);
      if (!tier) throw new Error(`Tier ${msg.tierKey} is not loaded`);
      const wave = msg.wave instanceof Float32Array ? msg.wave : new Float32Array(msg.wave);
      const res = await transcribeTier(tier, wave, msg.opts || {}, (text) => postStatus(id, text), controller.signal);
      self.postMessage({ type: "response", id, ok: true, data: res });
    } else if (type === "start-stream") {
      const port = e.ports && e.ports[0] ? e.ports[0] : null;
      const res = await startStream(msg, port);
      self.postMessage({ type: "response", id, ok: true, data: res });
    } else if (type === "stop-stream") {
      const res = await stopStream(msg, controller.signal);
      const transfer = res.pcm && res.pcm.buffer ? [res.pcm.buffer] : [];
      self.postMessage({ type: "response", id, ok: true, data: res }, transfer);
    } else if (type === "flush-sliding-window") {
      if (activeStream && !activeStream.stateful) {
        while (activeStream.evalRunning) {
          await new Promise((r) => setTimeout(r, 15));
        }
        await maybeRunSlidingWindow(activeStream, { force: true });
      }
      self.postMessage({ type: "response", id, ok: true, data: { devanagari: activeStream ? activeStream.lastDeva : "" } });
    } else {
      throw new Error(`Unknown worker message type: ${type}`);
    }
  } catch (err) {
    self.postMessage({
      type: "response",
      id,
      ok: false,
      aborted: isAbortError(err),
      error: err && err.message ? err.message : String(err),
    });
  } finally {
    if (id != null) activeControllers.delete(id);
  }
}

if (typeof self !== "undefined") {
  self.onmessage = handleWorkerMessage;
}
