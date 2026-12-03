# 04 · Dual-script output (Devanagari + natural Romanized Nepali)

## Design
The acoustic model is a **Devanagari-only CTC model** (SentencePiece-512 over normalised Devanagari). Romanized output is produced by a deterministic,
context-free, per-word **rule-based romanizer** applied to *finalised* words, so one acoustic pass yields both scripts and streaming stays cheap
(~1 µs/char). Rationale: no Romanized training labels exist (real human-typed Roman↔Devanagari pairs are rare), and the Devanagari spelling already
disambiguates the sounds; the hard direction (Roman→Devanagari) is handled by the separate TransliterationLM.

Code: `code/shrota3/romanize.py` (Python reference, 270 lines) ⇄ `web_frontend_pro/js/romanize.js` + `rom_tables.js` (faithful JS port; also in the public
site `js/`), tests `code/tests/test_dual_script.py`; JS↔Python parity is a gate in the site repo (`npm test` in the original asr repo: romanizer 16/16 vectors,
greedy transcripts identical on 12/12 clips) — as reported in sprint 5; the JS test files (`tests/*.mjs`, `package.json`) are **not present** in the current public `asr` repo, only `web_frontend_pro/fbank_parity_test.mjs` is in this pack.

## Observed quirks (found while running `offline_demo` on the 12 shipped sample clips; see `../evidence/demo_output_12_samples_*.txt`)
* Stray/doubled virama from the acoustic model (e.g. `तिखार््ने`) passes through the romanizer as a raw `्` (`tikhar्ne`) — add a Devanagari clean-up pass (collapse `््`, drop dangling virama/matra at word start) **before** romanizing; also worth a CTC-level fix (the model emits `्` pieces twice).
* व → `w` (`sambhaw`, `prabhaw`); native typing is usually `v` after consonant clusters/`b` in some words (`sambhav`, `prabhav`) — rule candidates to evaluate against human-typed Roman data.
* `casual` style turns ष/श into `s` and ञ/ण into `n`, which is correct for chat typing but ambiguous when read back; `standard` is the safe default for display.
* Long vowels are collapsed (`ी→i`, `ू→u`) in both styles — intentional (natural typing), loses information needed for round-trip.

## Styles
| | `standard` (readable) | `casual` (how people type chat Nepali) |
|---|---|---|
| छ | `chha` | `x` (`xa`, `xaina`) |
| श/ष | `sh` | `s` |
| initial आ | `aa` | `a` |
| फ | `ph` | `f` |
| क्ष | `ksh` | `ksh` |
Examples (tested): नेपाली→nepali · राम्रो→ramro · घर→ghar (final schwa deleted) · म→ma (monosyllable keeps schwa) · छ→chha/xa · गर्छ→garchha/garxa (schwa kept after conjunct) ·
हुन्छ→hunchha/hunxa · मान्छे→manchhe/manxe · तपाईं→tapai · क्षेत्र→kshetra · ज्ञान→gyan · श्रीमान्→shriman · स्वास्थ्य→swasthya · संसार→sansar · digits → ASCII · danda → `.` ·
Latin tokens pass through · English loan-words in Devanagari go through a suffix-aware lexicon (कम्प्युटरमा→computerma).

## API (Python)
`shrota3/infer.py::ShrotaASR(ckpt|onnx, spm, cmvn, style)` → `.transcribe(wave, script="devanagari"|"romanized"|"both")` returns `{devanagari, romanized, pairs[(deva, roman)]}`;
`.stream(chunks)` yields an event per 320 ms with `stable_words` (all but the last word are stable) and rendered text; `StreamingRomanizer` for incremental use. CLI: `python -m shrota3.infer --wav x.wav --onnx model.int8.onnx --spm spm512.model --cmvn cmvn.json --script both --style casual`.

## Known limitations / open work
* Romanization is **rule-based, not learned**: there is no measurement of how well it matches how Nepalis actually type (no human Roman reference set for speech output). A
  proper evaluation would be: take TLM's human-typed Roman test words/sentences (Aksharantar `nep`, Byakaran-47, chat-hand-113 — see `../transliterationlm/`), romanize their Devanagari side with
  both styles, and measure exact-match/CER against the human Roman → picks the better default rules, and could add an `n-best`/variant list per word (e.g. `chha|xa|chha`).
* Round-trip consistency (Roman → TLM → Devanagari ≈ original) is a useful automatic test of romanizer "naturalness"; **not run yet**. See `../transliterationlm/PLAN_V4_ROMANIZED_AND_ASR_LINK.md`.
* Context-free: no disambiguation of loan-words/names beyond the lexicon; English words spoken inside Nepali are transcribed as Devanagari by the acoustic model and only romanized back via the lexicon (no true code-switch ASR).
* Romanized WER is not defined without a reference; everything quoted in this pack is **Devanagari** WER/CER.
