// Devanagari -> natural Romanized Nepali. Rule-based transliteration.
import { ROM_TABLES } from "./rom_tables.js";

const DEFAULT_SHARED_RULES = {
  schema_version: "linguistic-rules.v1",
  va_rule_policy: "sakhiya_v4",
  va_loanword_exceptions: ["आवश्यक", "आवाज", "किवर्ड", "कुवा", "जवाफ", "जुवा", "तिवारी", "देवर", "धुवा", "नवाब", "नेटवर्क", "पासवर्ड", "फायरवाल", "बुवा", "मेवा", "वर्क", "वर्ल्ड", "वाइफाइ", "वाइल्ड", "वाक्य", "वाच", "वाचक", "वाणी", "वातावरण", "वान", "वायु", "वार", "वार्ता", "वालमार्ट", "वालेट", "वाशिंगटन", "वाह", "वाहवाही", "विकिपिडिया", "विकी", "विन्डोज", "वेब", "वेबसाइट", "सफ्टवेयर", "सवाल", "सेवा", "हवाइ", "हवाई", "हार्डवेयर"],
  va_prev_vowels: ["ा", "े", "ो", "ौ", "ै", "अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ"],
  english_keep_list: ["acid", "algebra", "android", "answer", "api", "app", "apps", "assignment", "atm", "atom", "audio", "bbs", "bca", "biology", "bsc", "c++", "calculus", "cee", "cgpa", "chapter", "chatgpt", "chemistry", "cm", "code", "coding", "computer", "cpu", "css", "csv", "dna", "doc", "docx", "download", "electron", "email", "english", "equation", "exam", "facebook", "file", "folder", "formula", "gb", "geometry", "ghz", "github", "gm", "gmail", "google", "gpa", "gpu", "grade", "graph", "hardware", "hdd", "homework", "hr", "html", "http", "https", "hz", "ict", "image", "instagram", "internet", "ioe", "ios", "java", "js", "json", "kb", "kg", "khz", "km", "kotlin", "lan", "lemma", "linux", "login", "logout", "math", "maths", "matrix", "mb", "mcq", "mcqs", "messenger", "mg", "mhz", "ml", "mm", "mock", "model", "molecule", "msc", "neb", "neutron", "npr", "nrs", "numerical", "otp", "paper", "password", "pdf", "php", "physics", "pls", "plz", "ppt", "programming", "proof", "proton", "python", "qr", "question", "quiz", "react", "rna", "rollno", "rs", "science", "screenshot", "signup", "sms", "software", "solution", "sql", "ssd", "syllabus", "tb", "tcp", "teams", "thanks", "theorem", "thx", "tiktok", "tissue", "trigonometry", "twitter", "udp", "ui", "unit", "upload", "url", "usb", "usd", "username", "ux", "vector", "wan", "web", "whatsapp", "wifi", "windows", "www", "xls", "youtube", "zoom"],
  nepali_suffixes: {
    devanagari: ["हरूलाई", "हरुलाई", "हरूको", "हरुको", "हरूले", "हरुले", "हरूका", "हरूबाट", "हरूमा", "हरूसँग", "चाहिँ", "जस्ता", "जस्तो", "द्वारा", "देखि", "प्रति", "भन्दा", "बाट", "लाई", "वाला", "सँग", "सँगै", "संग", "सम्म", "हरु", "हरू", "तिर", "पनि", "का", "की", "को", "त", "नै", "मा", "मै", "ले"],
  },
};

let SHARED_RULES = DEFAULT_SHARED_RULES;
let VA_LOAN_W = DEFAULT_SHARED_RULES.va_loanword_exceptions;
let VA_PREV_V = new Set(DEFAULT_SHARED_RULES.va_prev_vowels);
let EN_KEEP = new Set(DEFAULT_SHARED_RULES.english_keep_list);
let SHARED_SUFFIXES = [...DEFAULT_SHARED_RULES.nepali_suffixes.devanagari].sort((a, b) => b.length - a.length);

export function setSharedLinguisticRules(rules) {
  if (!rules || typeof rules !== "object") return SHARED_RULES;
  SHARED_RULES = rules;
  if (Array.isArray(rules.va_loanword_exceptions)) VA_LOAN_W = rules.va_loanword_exceptions.slice();
  if (Array.isArray(rules.va_prev_vowels)) VA_PREV_V = new Set(rules.va_prev_vowels);
  if (Array.isArray(rules.english_keep_list)) EN_KEEP = new Set(rules.english_keep_list.map((w) => String(w).toLowerCase()));
  if (rules.nepali_suffixes && Array.isArray(rules.nepali_suffixes.devanagari)) {
    SHARED_SUFFIXES = [...new Set([...ROM_TABLES.SUFFIXES, ...rules.nepali_suffixes.devanagari])].sort((a, b) => b.length - a.length);
  }
  return SHARED_RULES;
}

export async function loadSharedLinguisticRules(url = "data/linguistic-rules.v1.json") {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  const rules = await resp.json();
  return setSharedLinguisticRules(rules);
}

export function shouldMapVaToBa(word, charIdx) {
  const w = String(word || "").normalize("NFC");
  if (!w || !w.includes("व") || VA_LOAN_W.some((lw) => w.startsWith(lw))) return false;
  const ch = Array.from(w);
  if (charIdx < 0 || charIdx >= ch.length || ch[charIdx] !== "व") return false;
  const pv = charIdx > 0 ? ch[charIdx - 1] : "";
  if (pv === "्" || VA_PREV_V.has(pv)) return false;
  return true;
}

export function applySharedVaRule(word) {
  const w = String(word || "").normalize("NFC");
  if (!w.includes("व") || VA_LOAN_W.some((lw) => w.startsWith(lw))) return w;
  const ch = Array.from(w);
  for (let i = 0; i < ch.length; i++) {
    if (ch[i] !== "व") continue;
    const pv = i > 0 ? ch[i - 1] : "";
    if (pv === "्" || VA_PREV_V.has(pv)) continue;
    ch[i] = "ब";
  }
  return ch.join("");
}

export function isEnglishKeep(word) {
  const w = String(word || "").replace(/^[^A-Za-z0-9+]+|[^A-Za-z0-9+]+$/g, "").toLowerCase();
  return !!w && EN_KEEP.has(w);
}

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
  constructor(style = "standard", loanwords = true, { sharedRules = true } = {}) {
    this.style = style; this.loanwords = loanwords; this.sharedRules = sharedRules;
    this.cons = { ...CONS };
    if (style === "casual") Object.assign(this.cons, { "छ": "x", "श": "s", "ष": "s", "ङ": "ng", "फ": "f" });
    this.cache = new Map();
  }

  shouldMapVaToBa(w, charIdx) {
    if (this.sharedRules) return shouldMapVaToBa(w, charIdx);
    const units = splitClusters(String(w || "").normalize("NFC"));
    let pos = 0;
    for (let k = 0; k < units.length; k++) {
      const u = units[k];
      if (u[0] === "C" && u[1] === "व" && pos === charIdx) return k === 0 && u[2] !== null && u[2] !== "";
      pos += u[0] === "C" ? 1 + (u[2] !== null ? 1 : 0) : 1;
    }
    return false;
  }

  isEnglishKeep(w) {
    return this.sharedRules ? isEnglishKeep(w) : false;
  }

  rules(w0) {
    let w = w0.replaceAll("ीं", "ी").replaceAll("ईं", "ई").replaceAll("ीँ", "ी");
    if (this.sharedRules) w = applySharedVaRule(w);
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
        if (c === "व" && !this.sharedRules) r = k === 0 && vowel !== null && vowel !== "" ? "b" : "w";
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
      const sufs = this.sharedRules ? SHARED_SUFFIXES : SUFFIXES;
      for (const suf of sufs) {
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
