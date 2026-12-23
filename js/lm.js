// Pruned interpolated absolute-discount word 3-gram (CSR layout).
const UNK_PEN = 0.01;
const OOV_FLOOR_OFFSET = 1.0;
const SLM1_HEADER_BYTES = 64;
const SLM1_VERSION = 1;
const SLM2_HEADER_BYTES = 88;
const SLM2_VERSION = 2;
const SLM2_FLAG_U16_WORD_IDS = 1;
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const LM_PROGRESS_INTERVAL_MS = 100;
const LM_PROGRESS_MIN_BYTES = 512 * 1024;

export const SHROTA_CACHE_NAME = "shrota-v5";

const lmCache = new Map();

export function clearLMCache() {
  lmCache.clear();
}

export function createAbortError(message = "Download cancelled") {
  const err = new Error(message);
  err.name = "AbortError";
  return err;
}

export function isAbortError(err) {
  return Boolean(err && (err.name === "AbortError" || err.aborted === true));
}

export function buildCacheKey(url, cacheVersion = null) {
  const raw = String(url);
  if (!cacheVersion) return raw;
  try {
    const u = new URL(raw);
    u.searchParams.set("v", String(cacheVersion));
    return u.href;
  } catch {
    const sep = raw.includes("?") ? "&" : "?";
    return `${raw}${sep}v=${encodeURIComponent(String(cacheVersion))}`;
  }
}

export async function openShrotaCache() {
  if (typeof caches === "undefined" || !caches || typeof caches.open !== "function") return null;
  try {
    return await caches.open(SHROTA_CACHE_NAME);
  } catch {
    return null;
  }
}

function parseRespLength(resp) {
  const enc = resp.headers && resp.headers.get("content-encoding");
  if (enc && enc.toLowerCase() !== "identity") return null;
  const raw = resp.headers && resp.headers.get("content-length");
  if (!raw || !/^\d+$/.test(raw.trim())) return null;
  const n = Number(raw.trim());
  return Number.isSafeInteger(n) && n >= 0 ? n : null;
}

async function readResponseBytes(resp, { signal = null, onProgress = null, fallbackTotal = 0 } = {}) {
  if (signal?.aborted) throw createAbortError();
  const total = parseRespLength(resp) ?? fallbackTotal;
  if (!resp.body || typeof resp.body.getReader !== "function") {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (signal?.aborted) throw createAbortError();
    if (onProgress) onProgress(buf.byteLength, total || buf.byteLength);
    return buf;
  }
  const reader = resp.body.getReader();
  const onAbort = () => {
    reader.cancel().catch(() => {});
  };
  if (signal) signal.addEventListener("abort", onAbort, { once: true });
  const chunks = [];
  let got = 0;
  let lastTime = -Infinity;
  let lastBytes = 0;
  try {
    for (;;) {
      if (signal?.aborted) throw createAbortError();
      const { done, value } = await reader.read();
      if (signal?.aborted) throw createAbortError();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      if (onProgress) {
        const now = typeof performance !== "undefined" ? performance.now() : Date.now();
        if (now - lastTime >= LM_PROGRESS_INTERVAL_MS || got - lastBytes >= LM_PROGRESS_MIN_BYTES) {
          lastTime = now;
          lastBytes = got;
          onProgress(got, total);
        }
      }
    }
  } catch (err) {
    if (signal?.aborted) throw createAbortError();
    throw err;
  } finally {
    if (signal) signal.removeEventListener("abort", onAbort);
  }
  if (onProgress) onProgress(got, total || got);
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function align8(n) {
  return Math.ceil(n / 8) * 8;
}

function hasSLM1Magic(bytes) {
  return (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x53 &&
    bytes[1] === 0x4c &&
    bytes[2] === 0x4d &&
    bytes[3] === 0x31
  );
}

function hasSLM2Magic(bytes) {
  return (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x53 &&
    bytes[1] === 0x4c &&
    bytes[2] === 0x4d &&
    bytes[3] === 0x32
  );
}

function parseSLM1(buffer) {
  if (buffer.byteLength < SLM1_HEADER_BYTES) {
    throw new Error(
      `Invalid SLM1 binary LM: truncated header (${buffer.byteLength} < ${SLM1_HEADER_BYTES} bytes)`
    );
  }
  const dv = new DataView(buffer);
  const version = dv.getUint32(4, true);
  if (version !== SLM1_VERSION) {
    throw new Error(`Unsupported SLM1 binary LM version: ${version}`);
  }
  const order = dv.getUint32(8, true);
  if (order < 1 || order > 3) {
    throw new Error(`Invalid SLM1 binary LM order: ${order}`);
  }
  const V = dv.getUint32(12, true);
  const D = dv.getFloat64(16, true);
  if (!Number.isFinite(D)) {
    throw new Error("Invalid SLM1 binary LM: non-finite discount D");
  }
  const N = dv.getUint32(24, true);
  const wordsByteLen = dv.getUint32(28, true);
  const nUni = dv.getUint32(32, true);
  const nBiCtx = dv.getUint32(36, true);
  const nBiEnt = dv.getUint32(40, true);
  const nTriCtx = dv.getUint32(44, true);
  const nTriEnt = dv.getUint32(48, true);

  let off = SLM1_HEADER_BYTES;
  const wordsOff = off;
  off = align8(off + wordsByteLen);
  const uniOff = off; off = align8(off + nUni * 4);
  const bcOff = off; off = align8(off + nBiCtx * 4);
  const boOff = off; off = align8(off + (nBiCtx + 1) * 4);
  const btOff = off; off = align8(off + nBiCtx * 4);
  const bnOff = off; off = align8(off + nBiCtx * 4);
  const bwOff = off; off = align8(off + nBiEnt * 4);
  const bkOff = off; off = align8(off + nBiEnt * 4);
  const tcOff = off; off = align8(off + nTriCtx * 8);
  const toOff = off; off = align8(off + (nTriCtx + 1) * 4);
  const ttOff = off; off = align8(off + nTriCtx * 4);
  const tnOff = off; off = align8(off + nTriCtx * 4);
  const twOff = off; off = align8(off + nTriEnt * 4);
  const tkOff = off;
  const minEnd = tkOff + nTriEnt * 4;

  if (!Number.isSafeInteger(minEnd) || buffer.byteLength < minEnd) {
    throw new Error(
      `Invalid SLM1 binary LM: truncated payload (${buffer.byteLength} < ${minEnd} bytes)`
    );
  }

  let words;
  if (nUni === 0) {
    if (wordsByteLen !== 0) {
      throw new Error(`Invalid SLM1 binary LM: non-empty vocabulary (${wordsByteLen} bytes) for 0 words`);
    }
    words = [];
  } else {
    const wordsText = new TextDecoder("utf-8", { fatal: true }).decode(
      new Uint8Array(buffer, wordsOff, wordsByteLen)
    );
    words = wordsText.split("\0");
    if (words.length !== nUni) {
      throw new Error(
        `Invalid SLM1 binary LM: corrupt vocabulary (expected ${nUni} words, decoded ${words.length})`
      );
    }
  }

  const uni = new Uint32Array(buffer, uniOff, nUni);
  const bc = new Uint32Array(buffer, bcOff, nBiCtx);
  const bo = new Uint32Array(buffer, boOff, nBiCtx + 1);
  const bt = new Uint32Array(buffer, btOff, nBiCtx);
  const bn = new Uint32Array(buffer, bnOff, nBiCtx);
  const bw = new Uint32Array(buffer, bwOff, nBiEnt);
  const bk = new Uint32Array(buffer, bkOff, nBiEnt);
  const tc = new Float64Array(buffer, tcOff, nTriCtx);
  const to = new Uint32Array(buffer, toOff, nTriCtx + 1);
  const tt = new Uint32Array(buffer, ttOff, nTriCtx);
  const tn = new Uint32Array(buffer, tnOff, nTriCtx);
  const tw = new Uint32Array(buffer, twOff, nTriEnt);
  const tk = new Uint32Array(buffer, tkOff, nTriEnt);

  if (bo[nBiCtx] !== nBiEnt) {
    throw new Error(`Invalid SLM1 binary LM: corrupt bigram CSR offset (${bo[nBiCtx]} != ${nBiEnt})`);
  }
  if (to[nTriCtx] !== nTriEnt) {
    throw new Error(`Invalid SLM1 binary LM: corrupt trigram CSR offset (${to[nTriCtx]} != ${nTriEnt})`);
  }

  return { format: 1, order, D, V, N, words, uni, bc, bo, bt, bn, bw, bk, tc, to, tt, tn, tw, tk };
}

function parseSLM2(buffer) {
  if (buffer.byteLength < SLM2_HEADER_BYTES) {
    throw new Error(
      `Invalid SLM2 binary LM: truncated header (${buffer.byteLength} < ${SLM2_HEADER_BYTES} bytes)`
    );
  }
  const dv = new DataView(buffer);
  const version = dv.getUint32(4, true);
  if (version !== SLM2_VERSION) {
    throw new Error(`Unsupported SLM2 binary LM version: ${version}`);
  }
  const flags = dv.getUint32(8, true);
  if ((flags & ~SLM2_FLAG_U16_WORD_IDS) !== 0) {
    throw new Error(`Unsupported SLM2 binary LM flags: ${flags}`);
  }
  const useU16 = (flags & SLM2_FLAG_U16_WORD_IDS) !== 0;
  const widBytes = useU16 ? 2 : 4;
  const WidArray = useU16 ? Uint16Array : Uint32Array;

  const order = dv.getUint32(12, true);
  if (order < 1 || order > 3) {
    throw new Error(`Invalid SLM2 binary LM order: ${order}`);
  }
  const V = dv.getUint32(16, true);
  const N = dv.getUint32(20, true);
  const D = dv.getFloat64(24, true);
  const logMin = dv.getFloat64(32, true);
  const logMax = dv.getFloat64(40, true);
  const oovFloor = dv.getFloat64(48, true);
  if (
    !Number.isFinite(D) ||
    !Number.isFinite(logMin) ||
    !Number.isFinite(logMax) ||
    !Number.isFinite(oovFloor) ||
    logMax <= logMin
  ) {
    throw new Error("Invalid SLM2 binary LM: non-finite or invalid quantization parameters");
  }

  const wordsByteLen = dv.getUint32(56, true);
  const nUni = dv.getUint32(60, true);
  const nBiCtx = dv.getUint32(64, true);
  const nBiEnt = dv.getUint32(68, true);
  const nTriH0 = dv.getUint32(72, true);
  const nTriCtx = dv.getUint32(76, true);
  const nTriEnt = dv.getUint32(80, true);

  let off = SLM2_HEADER_BYTES;
  const wordsOff = off; off = align8(off + wordsByteLen);
  const wordOffsetsOff = off; off = align8(off + (nUni + 1) * 4);
  const uniQOff = off; off = align8(off + nUni * 2);

  const bcOff = off; off = align8(off + nBiCtx * widBytes);
  const boOff = off; off = align8(off + (nBiCtx + 1) * 4);
  const bBowQOff = off; off = align8(off + nBiCtx * 2);
  const bwOff = off; off = align8(off + nBiEnt * widBytes);
  const bProbQOff = off; off = align8(off + nBiEnt * 2);

  const tc0Off = off; off = align8(off + nTriH0 * widBytes);
  const tc0oOff = off; off = align8(off + (nTriH0 + 1) * 4);
  const tc1Off = off; off = align8(off + nTriCtx * widBytes);
  const toOff = off; off = align8(off + (nTriCtx + 1) * 4);
  const tBowQOff = off; off = align8(off + nTriCtx * 2);
  const twOff = off; off = align8(off + nTriEnt * widBytes);
  const tProbQOff = off;
  const minEnd = tProbQOff + nTriEnt * 2;

  if (!Number.isSafeInteger(minEnd) || buffer.byteLength < minEnd) {
    throw new Error(
      `Invalid SLM2 binary LM: truncated payload (${buffer.byteLength} < ${minEnd} bytes)`
    );
  }

  const wordsBytes = new Uint8Array(buffer, wordsOff, wordsByteLen);
  const wordOffsets = new Uint32Array(buffer, wordOffsetsOff, nUni + 1);
  const uniQ = new Uint16Array(buffer, uniQOff, nUni);
  const bc = new WidArray(buffer, bcOff, nBiCtx);
  const bo = new Uint32Array(buffer, boOff, nBiCtx + 1);
  const bBowQ = new Uint16Array(buffer, bBowQOff, nBiCtx);
  const bw = new WidArray(buffer, bwOff, nBiEnt);
  const bProbQ = new Uint16Array(buffer, bProbQOff, nBiEnt);
  const tc0 = new WidArray(buffer, tc0Off, nTriH0);
  const tc0o = new Uint32Array(buffer, tc0oOff, nTriH0 + 1);
  const tc1 = new WidArray(buffer, tc1Off, nTriCtx);
  const to = new Uint32Array(buffer, toOff, nTriCtx + 1);
  const tBowQ = new Uint16Array(buffer, tBowQOff, nTriCtx);
  const tw = new WidArray(buffer, twOff, nTriEnt);
  const tProbQ = new Uint16Array(buffer, tProbQOff, nTriEnt);

  if (wordOffsets[0] !== 0 || wordOffsets[nUni] !== wordsByteLen) {
    throw new Error(
      `Invalid SLM2 binary LM: corrupt vocabulary offsets (${wordOffsets[0]}..${wordOffsets[nUni]} vs ${wordsByteLen})`
    );
  }
  if (bo[0] !== 0 || bo[nBiCtx] !== nBiEnt) {
    throw new Error(`Invalid SLM2 binary LM: corrupt bigram CSR offset (${bo[nBiCtx]} != ${nBiEnt})`);
  }
  if (tc0o[0] !== 0 || tc0o[nTriH0] !== nTriCtx) {
    throw new Error(`Invalid SLM2 binary LM: corrupt trigram h0 offset (${tc0o[nTriH0]} != ${nTriCtx})`);
  }
  if (to[0] !== 0 || to[nTriCtx] !== nTriEnt) {
    throw new Error(`Invalid SLM2 binary LM: corrupt trigram CSR offset (${to[nTriCtx]} != ${nTriEnt})`);
  }

  return {
    format: 2,
    order,
    D,
    V,
    N,
    logMin,
    logMax,
    oovFloor,
    wordsBytes,
    wordOffsets,
    nUni,
    uniQ,
    bc,
    bo,
    bBowQ,
    bw,
    bProbQ,
    tc0,
    tc0o,
    tc1,
    to,
    tBowQ,
    tw,
    tProbQ,
  };
}

export function parseBinaryLM(buffer) {
  if (!IS_LITTLE_ENDIAN) {
    throw new Error("SLM1/SLM2 binary LM requires a little-endian host");
  }
  if (!(buffer instanceof ArrayBuffer)) {
    throw new Error("Invalid SLM1/SLM2 binary LM: expected ArrayBuffer");
  }
  if (buffer.byteLength < 4) {
    throw new Error(
      `Invalid SLM1/SLM2 binary LM: truncated header (${buffer.byteLength} < 4 bytes)`
    );
  }
  const head = new Uint8Array(buffer, 0, 4);
  if (hasSLM2Magic(head)) {
    return parseSLM2(buffer);
  }
  if (hasSLM1Magic(head)) {
    return parseSLM1(buffer);
  }
  throw new Error("Invalid SLM1/SLM2 binary LM: bad magic header");
}

export function loadLM(url, { signal = null, onProgress = null, cacheVersion = null, fallbackTotal = 0 } = {}) {
  if (signal?.aborted) return Promise.reject(createAbortError());
  const key = buildCacheKey(url, cacheVersion);
  const cached = lmCache.get(key);
  if (cached) return cached;
  const promise = (async () => {
    const cache = await openShrotaCache();
    let gzBytes = null;
    let fromCache = false;
    if (cache) {
      try {
        const hit = await cache.match(key);
        if (hit && hit.ok) {
          if (signal?.aborted) throw createAbortError();
          gzBytes = new Uint8Array(await hit.arrayBuffer());
          fromCache = true;
          if (onProgress) onProgress(gzBytes.byteLength, gzBytes.byteLength, { fromCache: true });
        }
      } catch (err) {
        if (isAbortError(err)) throw err;
        gzBytes = null;
      }
    }
    if (!gzBytes) {
      let res;
      try {
        res = await fetch(url, signal ? { signal } : undefined);
      } catch (err) {
        if (signal?.aborted || isAbortError(err)) throw createAbortError();
        throw err;
      }
      if (!res.ok) throw new Error(`LM fetch failed: ${res.status}`);
      gzBytes = await readResponseBytes(res, { signal, onProgress, fallbackTotal });
    }
    if (signal?.aborted) throw createAbortError();
    const stream = new Response(gzBytes).body.pipeThrough(new DecompressionStream("gzip"));
    const buf = await new Response(stream).arrayBuffer();
    if (signal?.aborted) throw createAbortError();
    const head = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
    const lm = hasSLM2Magic(head) || hasSLM1Magic(head)
      ? new NgramLM(parseBinaryLM(buf))
      : new NgramLM(JSON.parse(new TextDecoder().decode(buf)));
    if (cache && !fromCache && !signal?.aborted) {
      try {
        await cache.put(
          key,
          new Response(gzBytes, {
            status: 200,
            headers: {
              "Content-Type": "application/gzip",
              "Content-Length": String(gzBytes.byteLength),
            },
          })
        );
      } catch {
        /* ignore quota or restricted storage errors */
      }
    }
    return lm;
  })().catch((err) => {
    lmCache.delete(key);
    throw err;
  });
  lmCache.set(key, promise);
  return promise;
}

function findCount(ws, ks, s, e, w) {
  let lo = s, hi = e - 1;
  while (lo <= hi) {
    const m = (lo + hi) >>> 1, v = ws[m];
    if (v === w) return ks[m];
    if (v < w) lo = m + 1; else hi = m - 1;
  }
  return 0;
}

function findIndex(arr, key) {
  let lo = 0, hi = arr.length - 1;
  while (lo <= hi) {
    const m = (lo + hi) >>> 1, v = arr[m];
    if (v === key) return m;
    if (v < key) lo = m + 1; else hi = m - 1;
  }
  return -1;
}

function findIndexRange(arr, s, e, key) {
  let lo = s, hi = e - 1;
  while (lo <= hi) {
    const m = (lo + hi) >>> 1, v = arr[m];
    if (v === key) return m;
    if (v < key) lo = m + 1; else hi = m - 1;
  }
  return -1;
}

function compareUtf8Slice(target, targetLen, wordsBytes, start, end) {
  const sliceLen = end - start;
  const minLen = targetLen < sliceLen ? targetLen : sliceLen;
  for (let i = 0; i < minLen; i++) {
    const diff = target[i] - wordsBytes[start + i];
    if (diff !== 0) return diff;
  }
  return targetLen - sliceLen;
}

export class NgramLM {
  constructor(d) {
    this.d = d;
    this.order = d.order;
    this.D = d.D;
    this.V = d.V;
    this.N = d.N;
    this.uniDenom = this.N + UNK_PEN * (this.V + 1);
    this.cache = new Map();
    this.cacheSize = 0;

    if (d.format === 2) {
      this.isSLM2 = true;
      this.Vk = d.nUni;
      this.oovFloor = d.oovFloor;
      this.minIvLogprob = d.oovFloor + OOV_FLOOR_OFFSET;
      this.unkProb = this.uniDenom > 0 ? UNK_PEN / this.uniDenom : 1e-12;
      const expLut = new Float64Array(65536);
      expLut[0] = 0.0;
      const scale = (d.logMax - d.logMin) / 65534;
      for (let q = 1; q < 65536; q++) {
        expLut[q] = Math.exp(d.logMin + (q - 1) * scale);
      }
      this.expLut = expLut;
      this._encoder = new TextEncoder();
      this._encBuf = new Uint8Array(256);
      this._wordIdCache = new Map();
      this.bosId = this.wordId("<s>");
      this.eosId = this.wordId("</s>");
    } else {
      this.isSLM2 = false;
      const id = new Map();
      let minCnt = Infinity;
      for (let i = 0; i < d.words.length; i++) {
        const w = d.words[i];
        id.set(w, i);
        const c = d.uni[i];
        if (w !== "<s>" && c > 0 && c < minCnt) minCnt = c;
      }
      if (!Number.isFinite(minCnt)) minCnt = 1;
      const denom = this.uniDenom;
      this.minIvLogprob = denom > 0 ? Math.log((minCnt + UNK_PEN) / denom) : -20.0;
      this.oovFloor = this.minIvLogprob - OOV_FLOOR_OFFSET;
      this.id = id;
      this.Vk = d.words.length;
      this.bosId = id.has("<s>") ? id.get("<s>") : -1;
      this.eosId = id.has("</s>") ? id.get("</s>") : -1;
    }
  }

  wordId(w) {
    if (!this.isSLM2) {
      const v = this.id.get(w);
      return v === undefined ? -1 : v;
    }
    const cached = this._wordIdCache.get(w);
    if (cached !== undefined) return cached;

    const d = this.d;
    const nUni = d.nUni;
    if (nUni === 0) return -1;

    let bytes = this._encBuf;
    let len;
    const res = this._encoder.encodeInto(w, bytes);
    if (res.read === w.length) {
      len = res.written;
    } else {
      bytes = this._encoder.encode(w);
      len = bytes.byteLength;
      if (len > this._encBuf.byteLength) {
        this._encBuf = new Uint8Array(len * 2);
      }
    }

    const wordsBytes = d.wordsBytes;
    const wordOffsets = d.wordOffsets;
    let lo = 0, hi = nUni - 1, found = -1;
    while (lo <= hi) {
      const m = (lo + hi) >>> 1;
      const cmp = compareUtf8Slice(bytes, len, wordsBytes, wordOffsets[m], wordOffsets[m + 1]);
      if (cmp === 0) {
        found = m;
        break;
      }
      if (cmp < 0) hi = m - 1;
      else lo = m + 1;
    }

    if (this._wordIdCache.size > 65536) {
      this._wordIdCache.clear();
    }
    this._wordIdCache.set(w, found);
    return found;
  }

  logprobIds(h0, h1, wi) {
    const ord = this.order;
    if (ord < 3) h0 = -1;
    if (ord < 2) h1 = -1;
    const ctxKey = (h0 + 1) * (this.Vk + 1) + (h1 + 1);
    let inner = this.cache.get(ctxKey);
    if (inner !== undefined) {
      const hit = inner.get(wi);
      if (hit !== undefined) return hit;
    }
    const d = this.d;
    let r;
    if (this.isSLM2) {
      const expLut = this.expLut;
      const qUni = wi >= 0 ? d.uniQ[wi] : 0;
      const isOov = qUni === 0;
      let p = isOov ? this.unkProb : expLut[qUni];
      if (ord >= 2 && h1 >= 0) {
        const j = findIndex(d.bc, h1);
        if (j >= 0) {
          const qProb = wi >= 0 ? findCount(d.bw, d.bProbQ, d.bo[j], d.bo[j + 1], wi) : 0;
          p = expLut[qProb] + expLut[d.bBowQ[j]] * p;
        }
      }
      if (ord >= 3 && h0 >= 0 && h1 >= 0) {
        const i0 = findIndex(d.tc0, h0);
        if (i0 >= 0) {
          const j = findIndexRange(d.tc1, d.tc0o[i0], d.tc0o[i0 + 1], h1);
          if (j >= 0) {
            const qProb = wi >= 0 ? findCount(d.tw, d.tProbQ, d.to[j], d.to[j + 1], wi) : 0;
            p = expLut[qProb] + expLut[d.tBowQ[j]] * p;
          }
        }
      }
      r = Math.log(p);
      if (isOov && r < this.oovFloor) r = this.oovFloor;
    } else {
      const cnt = wi >= 0 ? d.uni[wi] : 0;
      let p = (cnt + UNK_PEN) / this.uniDenom;
      if (ord >= 2 && h1 >= 0) {
        const j = findIndex(d.bc, h1);
        if (j >= 0) {
          const tot = d.bt[j], nt = d.bn[j];
          if (tot > 0) {
            const c = wi >= 0 ? findCount(d.bw, d.bk, d.bo[j], d.bo[j + 1], wi) : 0;
            p = Math.max(c - this.D, 0) / tot + ((this.D * nt) / tot) * p;
          }
        }
      }
      if (ord >= 3 && h0 >= 0 && h1 >= 0) {
        const j = findIndex(d.tc, h0 * this.Vk + h1);
        if (j >= 0) {
          const tot = d.tt[j], nt = d.tn[j];
          if (tot > 0) {
            const c = wi >= 0 ? findCount(d.tw, d.tk, d.to[j], d.to[j + 1], wi) : 0;
            p = Math.max(c - this.D, 0) / tot + ((this.D * nt) / tot) * p;
          }
        }
      }
      r = Math.log(p);
      if (cnt <= 0 && r < this.oovFloor) r = this.oovFloor;
    }
    if (this.cacheSize > 400000) {
      this.cache.clear();
      this.cacheSize = 0;
      inner = undefined;
    }
    if (inner === undefined) {
      inner = new Map();
      this.cache.set(ctxKey, inner);
    }
    inner.set(wi, r);
    this.cacheSize++;
    return r;
  }

  logprob(hist, w) {
    const ord = this.order;
    if (ord <= 3) {
      const wi = this.wordId(w);
      if (ord <= 1) return this.logprobIds(-1, -1, wi);
      const len = hist.length;
      const h1 = len >= 1 ? this.wordId(hist[len - 1]) : this.bosId;
      if (ord === 2) return this.logprobIds(-1, h1, wi);
      const h0 = len >= 2 ? this.wordId(hist[len - 2]) : this.bosId;
      return this.logprobIds(h0, h1, wi);
    }
    const key = hist.join("\u0001") + "\u0002" + w;
    if (!this._fallbackCache) this._fallbackCache = new Map();
    const hit = this._fallbackCache.get(key);
    if (hit !== undefined) return hit;
    const d = this.d, h = Array(ord - 1).fill("<s>").concat(hist).slice(-(ord - 1));
    const wi = this.wordId(w);
    const cnt = wi >= 0 ? d.uni[wi] : 0;
    let p = (cnt + UNK_PEN) / this.uniDenom;
    const hi = h.map((x) => this.wordId(x));
    for (let k = 1; k < ord; k++) {
      const ctx = hi.slice(hi.length - k);
      if (Math.min(...ctx) < 0) continue;
      let j, tot, nt, s, e, ws, ks;
      if (k === 1) {
        j = findIndex(d.bc, ctx[0]); if (j < 0) continue;
        tot = d.bt[j]; nt = d.bn[j]; s = d.bo[j]; e = d.bo[j + 1]; ws = d.bw; ks = d.bk;
      } else {
        j = findIndex(d.tc, ctx[0] * this.Vk + ctx[1]); if (j < 0) continue;
        tot = d.tt[j]; nt = d.tn[j]; s = d.to[j]; e = d.to[j + 1]; ws = d.tw; ks = d.tk;
      }
      if (tot <= 0) continue;
      const c = wi >= 0 ? findCount(ws, ks, s, e, wi) : 0;
      p = Math.max(c - this.D, 0) / tot + ((this.D * nt) / tot) * p;
    }
    let r = Math.log(p);
    if (cnt <= 0 && r < this.oovFloor) r = this.oovFloor;
    if (this._fallbackCache.size > 400000) this._fallbackCache.clear();
    this._fallbackCache.set(key, r);
    return r;
  }
}
