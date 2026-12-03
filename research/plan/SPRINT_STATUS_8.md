# Sprint 8 — GPU box #2 lost (HTTP 410 Gone); recovery tooling, honest status

**Outcome: no new training, no new model, no new accuracy number this sprint.** The MoLab box given for this sprint
(`sb-3290ca28…`) answered **HTTP 410 "Gone"** on every path (with and without the token, checked from the dev sandbox) — the
same signature as the box loss in Sprint 6. Nothing could be run on a GPU, so nothing was started, and no result is claimed.
The dev sandbox has no GPU and no way to start/resurrect a MoLab box, so **nothing is currently training**.

## What survived (public HF `NikitHamal/shrota-pro-ckpt`, last upload 2026-12-03 00:34 UTC)
| item | state |
|---|---|
| `teacher/{best,last}.pt` | stage-1 24-layer w2v-BERT-2.0 CTC teacher (clean 105.6 h) |
| `t24/{best,last}.pt` | stage 2 (clean + IndicVoices v1/v2/v4/v5), 4 k steps finished, **best dev WER 32.14** (dev_slr54 36.7 / dev_fleurs 27.1 at step 4000) |
| `t24b/{best,last}.pt` | stage 3 (+IndicVoices v3, train-only) — was at ~step 6650 / 8000 when the box died (resumable, fresh optimizer) |
| logs | `logs/*.log` incl. `iv3_prep.log` (v3 cache: 445 h train total, all 4 leak checks = 0, frozen dev/test unchanged) |
| `NikitHamal/shrota-v3` | Base / Base-KD / IV-base checkpoints + ONNX (the model on the public site is still Shrota-Base + 3-gram beam) |

Lost with the box: raw data + the waveform caches (`cache`, `cache_iv`, `cache_iv3`), so the pipeline cannot simply be restarted —
the caches must be rebuilt first (≈ 100+ GB of downloads, mostly IndicVoices).

## What was added (tested only as far as stated)
* `scripts/box/pdl.py` — the resumable parallel downloader that previously existed only on the lost box (`iv3_prep.sh` calls it). Tested here against a real HF file (byte-identical, atomic completion).
* `scripts/box/bootstrap_fresh.sh` — one command on a new box: deps → restore checkpoints from HF → detached `prep_chain.sh`
  (starts IndicVoices downloads at once, builds the base cache, builds the IV cache, **aborts unless every leak check is 0**, builds the LM)
  → starts `supervisor.sh` (keepalive, HF checkpoint sync every 10 min, iv3 prep, `pipeline.sh`, all auto-restarted).
  **Syntax-checked only — it has not been run on a GPU box.** The stages it chains are the Sprint 5–7 scripts; expect to fix small path issues on the first run.

## How to resume (needs a human to start a new MoLab GPU box — I cannot)
```
# on the new box (token files /tmp/hf_token, /tmp/gitenv.sh, /tmp/molab_url, /tmp/molab_token must exist)
GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0 git clone https://github.com/NikitHamal/Shrota /work/Shrota
bash /work/Shrota/scripts/box/bootstrap_fresh.sh
tail -f /work/logs/prep_chain.out     # then chain.out / supervisor.log / current.log
```
Rough timeline: downloads+cache ≈ 2–4 h (network bound; the base cache and IV archives download in parallel), then `pipeline.sh`
resumes t24b (≈ 1.3 k steps left ≈ 15 min) → 16-layer student rounds with gated ship to the public `asr` site.
The ship gate (`scripts/box/gate.py`) is unchanged: nothing is published unless it beats the shipped model on the frozen test sets.

## Plan for the GPU hours after the pipeline (only after the clean baseline is beaten; none of this has been run)
1. Teacher-side: continue t24b with a longer low-LR tail; evaluate on the frozen sets with/without the 3-gram LM — the 24-layer teacher is the only system that clearly beats Base on read speech (FLEURS 25.1 WER).
2. Student: 16-layer prune → KD from the 24-layer teacher (logit KD on clean clips, CTC-only on gold IV audio); if the 16-layer int8 model is too large for the browser, ship as the "Pro" tier next to Fast.
3. Ablations to decide with held-out numbers only: speed perturbation + noise/RIR on IV audio; LM weight/beam retune on **dev** only.
4. TransliterationLM: see its repo plan (3-seed study showed no measurable gain from the 431 k Romanized mix; production unchanged).

## Standing (unchanged — see SPRINT_STATUS_5/7)
Shrota-Base + beam-LM is what is live. It does **not** beat the 580 M teacher on FLEURS, and no comparison against Ampixa/Namche is
claimed (no public model/API available). The previous message's goals of "best of Nepal" remain unmet and unproven.
