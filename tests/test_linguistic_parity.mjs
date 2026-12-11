#!/usr/bin/env node
/**
 * Shared linguistic parity test suite across:
 *   - asr/js/romanize.js (Shrota ASR)
 *   - Sakhiya/docs/voca_frontend.js (Sakhiya TTS)
 *   - data/linguistic-rules.v1.json (shared declarative table)
 *
 * Verifies:
 *   1. Zero व->ब decision mismatches on a golden Nepali test set (loanwords, native words, glides, post-vowel व).
 *   2. Zero English keep-list decision mismatches on the full keep-list + Nepali Romanized tokens.
 *   3. Feature flag reversibility (`sharedRules: false` reproduces legacy ASR behavior).
 *   4. Prints before-vs-after parity benchmark logs.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  Romanizer,
  setSharedLinguisticRules,
  shouldMapVaToBa,
  isEnglishKeep,
} from "../js/romanize.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ASR_ROOT = path.resolve(__dirname, "..");
const SAKHIYA_VOCA_PATH = process.env.SAKHIYA_VOCA_PATH || path.resolve(ASR_ROOT, "..", "Sakhiya", "docs", "voca_frontend.js");
const RULES_PATH = path.join(ASR_ROOT, "data", "linguistic-rules.v1.json");

const rules = JSON.parse(fs.readFileSync(RULES_PATH, "utf-8"));
setSharedLinguisticRules(rules);

// Load Sakhiya/docs/voca_frontend.js in a minimal VM sandbox if available
function loadSakhiyaVoca(vocaPath) {
  const sandbox = { window: { SK: { wordToPhones: () => [], normalize: (t) => t, F: { symbols: [] } } }, console };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(vocaPath, "utf-8"), sandbox, { filename: vocaPath });
  sandbox.window.SK.setLinguisticRules(rules);
  return sandbox.window.SK;
}

const GOLDEN_VA_WORDS = [
  // Loanword exceptions (व MUST stay w/v, NOT map to ब)
  "आवश्यक", "आवाज", "किवर्ड", "कुवा", "जवाफ", "जुवा", "तिवारी", "देवर", "धुवा", "नवाब",
  "नेटवर्क", "पासवर्ड", "फायरवाल", "बुवा", "मेवा", "वर्क", "वर्ल्ड", "वाइफाइ", "वाइल्ड",
  "वाक्य", "वाच", "वाचक", "वाणी", "वातावरण", "वान", "वायु", "वार", "वार्ता", "वालमार्ट",
  "वालेट", "वाशिंगटन", "वाह", "वाहवाही", "विकिपिडिया", "विकी", "विन्डोज", "वेब", "वेबसाइट",
  "सफ्टवेयर", "सवाल", "सेवा", "हवाइ", "हवाई", "हार्डवेयर",
  // Native Nepali words where व -> ब
  "वन", "वर्ष", "विकास", "विचार", "विद्यालय", "विदेश", "विज्ञान", "विवाह", "नव", "भवन",
  "जीवन", "पवन", "दिवस", "विश्वास", "विषय", "व्यवस्था", "प्रवेश", "संविधान", "विवरण",
  // Glides (after halanta ्) and post-vowel व (MUST stay w)
  "स्वागत", "स्वतन्त्र", "स्वस्थ", "द्वारा", "विश्व", "त्वचा", "भावात्मक", "देवा", "सेवक", "नवीन", "अवसर", "आवर",
];

const GOLDEN_EN_TOKENS = [
  ...rules.english_keep_list,
  // Non-keep Nepali Romanized tokens
  "namaste", "ghar", "ramro", "tapai", "hunchha", "dhanyabad", "kathmandu", "nepal", "bholi", "aaja",
];

const hasSakhiya = fs.existsSync(SAKHIYA_VOCA_PATH);
const SK = hasSakhiya ? loadSakhiyaVoca(SAKHIYA_VOCA_PATH) : null;

const romLegacy = new Romanizer("standard", true, { sharedRules: false });
const romShared = new Romanizer("standard", true, { sharedRules: true });

let vaTotal = 0;
let vaLegacyMismatches = 0;
let vaSharedMismatches = 0;
const legacyDiffs = [];

for (const word of GOLDEN_VA_WORDS) {
  const chars = Array.from(word);
  for (let i = 0; i < chars.length; i++) {
    if (chars[i] !== "व") continue;
    vaTotal++;
    const expected = SK ? SK.shouldMapVaToBa(word, i) : shouldMapVaToBa(word, i);
    const leg = romLegacy.shouldMapVaToBa(word, i);
    const sh = romShared.shouldMapVaToBa(word, i);
    if (leg !== expected) {
      vaLegacyMismatches++;
      if (legacyDiffs.length < 10) legacyDiffs.push({ word, idx: i, legacy: leg, shared: sh, expected });
    }
    if (sh !== expected) vaSharedMismatches++;
    assert.equal(sh, expected, `Shared व->ब mismatch for ${word}[${i}]: got ${sh}, expected ${expected}`);
  }
}

let enTotal = 0;
let enLegacyMismatches = 0;
let enSharedMismatches = 0;

for (const tok of GOLDEN_EN_TOKENS) {
  enTotal++;
  const expected = SK ? SK.isEnglishKeep(tok) : isEnglishKeep(tok);
  const leg = romLegacy.isEnglishKeep(tok);
  const sh = romShared.isEnglishKeep(tok);
  if (leg !== expected) enLegacyMismatches++;
  if (sh !== expected) enSharedMismatches++;
  assert.equal(sh, expected, `English keep-list mismatch for ${tok}: got ${sh}, expected ${expected}`);
  if (SK && expected) {
    assert.equal(SK.isEnglishWord(tok, false, false), true, `Sakhiya isEnglishWord should accept keep-list token ${tok}`);
  }
}

// Verify reversibility: legacy flag restores original ASR behavior on वन and वायु
assert.equal(romLegacy.word("वन"), "wan", "Legacy ASR should romanize वन as wan");
assert.equal(romShared.word("वन"), "ban", "Shared rules should romanize वन as ban");
assert.equal(romLegacy.word("वायु"), "bayu", "Legacy ASR should romanize वायु as bayu");
assert.equal(romShared.word("वायु"), "wayu", "Shared rules should romanize वायु (LOAN_W) as wayu");

// Verify suffixed loanwords work with shared suffixes
assert.equal(romShared.word("कम्प्युटरहरूमा"), "computerharuma");
assert.equal(romShared.word("मोबाइलसँग"), "mobilesang");

const report = {
  schema_version: rules.schema_version,
  sakhiya_cross_repo_verified: hasSakhiya,
  va_positions_tested: vaTotal,
  before_shared_rules: {
    va_mismatches: vaLegacyMismatches,
    english_keep_mismatches: enLegacyMismatches,
    sample_va_diffs: legacyDiffs,
  },
  after_shared_rules: {
    va_mismatches: vaSharedMismatches,
    english_keep_mismatches: enSharedMismatches,
  },
};

console.log(JSON.stringify(report, null, 2));
console.log(`PASS: 0/${vaTotal} va mismatches and 0/${enTotal} English keep-list mismatches after shared rules (was ${vaLegacyMismatches} va, ${enLegacyMismatches} keep before).`);
