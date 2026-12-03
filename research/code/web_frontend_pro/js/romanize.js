// Devanagari -> natural Romanized Nepali. Faithful port of shrota3/romanize.py (tests/test_romanize.mjs checks it against Python).
import { ROM_TABLES } from "./rom_tables.js";

const CONS = {
  "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
  "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
  "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "w", "श": "sh", "ष": "sh",
  "स": "s", "ह": "h", "ळ": "l", "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "j", "ड़": "r", "ढ़": "rh", "फ़": "f",
};
const INDEP = { "अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o" };
const MATRA = { "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o" };
const VIRAMA = "्", ANUSVARA = "ं", CANDRA = "ँ", VISARGA = "ः", NUKTA = "़";
const DIGIT = Object.fromEntries([...Array(10).keys()].map((i) => [String.fromCharCode(0x966 + i), String(i)]));
const PUNCT = { "।": ".", "॥": ".", "॰": "." };
const LABIAL = new Set("पफबभम"), VELAR = new Set("कखगघ"), PALATAL = new Set("चछजझ");
const NASAL_BEFORE = new Set([...VELAR, ...PALATAL, ..."टठडढतथदधनपफबभ"]);
const SUFFIXES = [...ROM_TABLES.SUFFIXES].sort((a, b) => b.length - a.length);
const NUM_RE = /^[\u0966-\u096f0-9]+(?:[.,][\u0966-\u096f0-9]+)*$/;
const EDGE_RE = /^([^\u0900-\u097f\p{L}\p{N}_]*)(.*?)([^\u0900-\u097f\p{L}\p{N}_]*)$/u;
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

function splitClusters(w) {
  const out = [], n = w.length;
  let i = 0;
  while (i < n) {
    const ch = w[i];
    if (own(INDEP, ch)) { out.push(["V", INDEP[ch], false]); i++; }
    else if (own(CONS, ch)) {
      let base = ch; i++;
      if (i < n && w[i] === NUKTA) { const nk = base + NUKTA; if (own(CONS, nk)) base = nk; i++; }
      let vowel = null;
      if (i < n && own(MATRA, w[i])) { vowel = MATRA[w[i]]; i++; }
      else if (i < n && w[i] === VIRAMA) { vowel = ""; i++; }
      out.push(["C", base, vowel]);
    } else if (ch === ANUSVARA || ch === CANDRA) { out.push(["N", ch]); i++; }
    else if (ch === VISARGA) { out.push(["H", "h"]); i++; }
    else if (own(MATRA, ch)) { out.push(["V", MATRA[ch], false]); i++; }
    else { out.push(["O", ch]); i++; }
  }
  return out;
}

export class Romanizer {
  constructor(style = "standard", loanwords = true) {
    this.style = style; this.loanwords = loanwords;
    this.cons = { ...CONS };
    if (style === "casual") Object.assign(this.cons, { "छ": "x", "श": "s", "ष": "s", "ङ": "ng", "फ": "f" });
    this.cache = new Map();
  }

  rules(w0) {
    const w = w0.replaceAll("ीं", "ी").replaceAll("ईं", "ई").replaceAll("ीँ", "ी");
    const units = splitClusters(w);
    if (!units.length) return "";
    const nSyll = units.filter((u) => (u[0] === "C" && u[2] !== "") || u[0] === "V").length;
    const out = [];
    for (let k = 0; k < units.length; k++) {
      const u = units[k], kind = u[0];
      if (kind === "V") {
        let v = u[1];
        if (v === "aa" && (k > 0 || this.style === "casual")) v = "a";
        out.push(v);
      } else if (kind === "N") {
        const nxt = units.slice(k + 1).find((x) => x[0] === "C");
        const nc = nxt ? nxt[1][0] : "";
        out.push(nc && LABIAL.has(nc) && units[k][1] === ANUSVARA ? "m" : "n");
      } else if (kind === "H") out.push("h");
      else if (kind === "O") { const c = u[1]; out.push(own(DIGIT, c) ? DIGIT[c] : own(PUNCT, c) ? PUNCT[c] : c); }
      else {
        const c = u[1], vowel = u[2];
        const nxt = k + 1 < units.length ? units[k + 1] : null;
        let r = own(this.cons, c) ? this.cons[c] : "";
        const prev = k ? units[k - 1] : null;
        const prevVirama = prev !== null && prev[0] === "C" && prev[2] === "";
        if (c === "व") r = k === 0 && vowel !== null && vowel !== "" ? "b" : "w";
        if (vowel === "" && nxt && nxt[0] === "C") {
          const nc = nxt[1];
          if (c === "क" && nc === "ष") { r = "ksh"; nxt[1] = "\0"; }
          else if (c === "ज" && nc === "ञ") { r = "gy"; nxt[1] = "\0"; }
          else if ("ङञण".includes(c) && c.length === 1 && NASAL_BEFORE.has(nc)) r = "n";
        }
        if (c === "\0") {
          if (vowel !== null && vowel !== "") out.push(vowel);
          else if (vowel === null) out.push("a");
          continue;
        }
        out.push(r);
        if (vowel === null) {
          const last = k === units.length - 1;
          if (!(last && nSyll > 1 && !prevVirama)) out.push("a");
        } else if (vowel) out.push(vowel);
      }
    }
    return out.join("").replaceAll("\0", "");
  }

  word(w) {
    if (!w) return w;
    if (this.cache.has(w)) return this.cache.get(w);
    if (!/[\u0900-\u097f]/.test(w)) return w;
    const w0 = w.normalize("NFC").replaceAll("\u200d", "").replaceAll("\u200c", "");
    const r = this.lex(w0);
    this.cache.set(w, r);
    return r;
  }

  lex(w) {
    let pre = "", core = w, post = "";
    const m = EDGE_RE.exec(w);
    if (m) { pre = m[1]; core = m[2]; post = m[3]; }
    if (NUM_RE.test(core)) return pre + [...core].map((c) => (own(DIGIT, c) ? DIGIT[c] : c)).join("") + this.punct(post);
    if (core.endsWith("।")) { core = core.slice(0, -1); post = "." + post; }
    return pre + this.core(core) + this.punct(post);
  }

  punct(p) { return [...p].map((c) => (own(PUNCT, c) ? PUNCT[c] : c)).join(""); }

  core(core) {
    const { LOAN, COMMON } = ROM_TABLES;
    if (this.loanwords && own(LOAN, core)) return LOAN[core];
    if (own(COMMON, core)) return this.styleCommon(COMMON[core]);
    if (this.loanwords) {
      for (const suf of SUFFIXES) {
        if (core.endsWith(suf) && core.length > suf.length) {
          const stem = core.slice(0, -suf.length);
          if (own(LOAN, stem)) return LOAN[stem] + this.rules(suf);
        }
      }
    }
    return this.rules(core);
  }

  styleCommon(r) {
    if (this.style === "casual") return { chha: "xa", chhaina: "xaina", huncha: "hunxa", aaj: "aja" }[r] ?? r;
    return { huncha: "hunchha" }[r] ?? r;
  }

  text(t) {
    return (t.normalize("NFC").match(/\s+|[^\s]+/g) || []).map((x) => (/^\s+$/.test(x) ? x : this.word(x))).join("");
  }
}
