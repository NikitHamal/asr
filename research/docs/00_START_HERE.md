# Shrota — offline hand-off pack (read this first)

Snapshot date: **2026-12-03**. Written for a capable engineer/agent that has **no internet and no GitHub/HF access** and
only has the files in this pack. Everything you need to understand, audit, reproduce and extend the project is in here
or is explicitly listed as *missing* (see `09_KNOWN_ISSUES_AND_GAPS.md`).

## What Shrota is
Nepali speech recognition (ASR) that runs on edge devices (browser WASM / Android / desktop CPU) and outputs **two scripts
from one acoustic pass**: Devanagari Nepali and natural Romanized Nepali (`नेपाली` → `nepali`, `हुन्छ` → `hunchha`/`hunxa`).
The companion project **TransliterationLM** goes the other way (typed Romanized Nepali → Devanagari).

## One-paragraph honest status
The only *shipped* model is **Shrota-Base v3 (18.8 M params, 21.6 MB INT8 ONNX, KD from w2v-BERT-2.0) + pruned word-3-gram beam
search**: **35.0 / 36.7 / 43.0 % strict WER** on the frozen leak-free test sets OpenSLR-54 / FLEURS / Common-Voice-17
(greedy: 37.0 / 39.0 / 48.9). A 580 M-parameter w2v-BERT-2.0 CTC teacher reaches 32.3 / **25.1** / 36.7 greedy but is not
edge-sized. The older "v2" numbers in the original README (31.9 % SLR54, 51.9 % FLEURS, "beats Whisper & MMS") were computed on
splits with sentence leakage and on pseudo-labelled "gold" and are **retracted** — do not quote them. The owner's goal
("ultra-accurate, minimal errors on any unseen audio") is **not yet met**: the gap to the teacher on FLEURS is ~11 WER points,
and MMS-1b-all (31.3 FLEURS) still beats every browser-sized Shrota model on read speech. Two GPU boxes were lost mid-run
(HTTP 410), so the last training sprints produced checkpoints but no new shipped model.

## Reading order (≈ 40 min)
| # | file | what you get |
|---|---|---|
| 1 | `01_STATE_OF_PLAY.md` | numbers, model inventory, what is live, what exists where |
| 2 | `02_DATA_AND_EVAL_PROTOCOL.md` | splits, leak checks, metrics, normalisation, rules you must not break |
| 3 | `03_MODELS_AND_CODE_MAP.md` | architecture, every directory/script, how to run inference offline |
| 4 | `04_DUAL_SCRIPT_ROMANIZATION.md` | the Devanagari + Romanized output design and its tests |
| 5 | `05_TRAINING_HISTORY_AND_LESSONS.md` | sprints 1–8, what worked / failed (with numbers) |
| 6 | `06_NEXT_STEPS_FOR_AGENT.md` | prioritised work list incl. what can be done **without a GPU** |
| 7 | `07_TRANSLITERATIONLM_BRIEF.md` | the Roman→Devanagari companion model |
| 8 | `08_RELEASE_ASSETS.md` | contents of each zip, how to reassemble split model files, checksums |
| 9 | `09_KNOWN_ISSUES_AND_GAPS.md` | discrepancies, unverified claims, lost scripts |

Raw material (all plain text/JSON): `../plan/` (original sprint docs, post-mortem, architecture, runbook), `../reports/`,
`../eval/`, `../evidence/` (per-run configs, test results, gz'd training curves, teacher logs, generated `RESULTS_TABLES.md`),
`../code/` (full source), `../transliterationlm/` (TLM docs + benchmark audit).

## Ground rules inherited from the owner (keep them)
1. **Scientific honesty.** Every number carries split + normaliser + decoder. No test-set tuning. No cross-split comparison.
2. **Zero leakage.** Speaker- *and* sentence-disjoint dev/test; all leak checks must be 0 before any training run.
3. **Pseudo-labelled / privately mined conversational & Vedic audio never enters a frozen dev/test split.** It may only be a
   *training-only* ablation, kept only if it lowers WER on clean held-out *unseen* audio.
4. Do not claim comparisons with systems we could not run (Ampixa/Namche: no public model/API).
5. No secrets in files, logs, commits (tokens live only in `/tmp` on boxes and are never part of this pack).
