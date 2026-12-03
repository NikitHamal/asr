# GPU runbook (Shrota v3)

## Before you start the GPU box — 2 decisions needed from the owner
1. **HF private storage is full.** Uploads fail with `Private storage limit reached for user NikitHamal`. The trainer degrades gracefully
   (keeps checkpoints on local disk, logs `[hf] upload … failed`) but a reaped GPU box would lose them. Fix one of:
   free private space (e.g. old `shrota-xl-ckpt` 2.6 GB, `sakhiya-*` repos — *not touched by us*), or set `"hf_repo"` to a **public** repo in `configs/*.json`
   (checkpoints are small: ema.pt ≈ 20–75 MB), or point `HF_ENDPOINT`/another store. Nothing was deleted or made public automatically.
2. Confirm license posture: SLR54 is CC-BY-SA-4.0, FLEURS CC-BY-4.0; models trained on them are fine to ship with attribution.

## Start
```bash
echo "$HF_TOKEN" > /tmp/hf_token        # never committed
bash scripts/gpu_launch.sh base          # idempotent: re-run after any interruption
tail -f /work/shrota3/logs/base.log
```
Live metrics: `/work/runs/base/metrics.jsonl` (one JSON per 50 steps + per eval; the MoLab dashboard cards read this file).

## What "healthy" looks like (from the CPU mini-run, see `reports/cpu_mini_run.md`)
* loss plateaus ≈ 5.3–5.5 for the first few hundred steps (all-blank phase) then drops sharply; InterCTC loss tracks the top loss.
* `audio_h_per_h` on the A/B GPU should be ≥ 2,000 for Base. If < 800, raise `num_workers` (data decode is CPU-side).
* `dev_wer` must fall monotonically after step ~3 k; if `gnorm` > 10 persistently lower `lr` by 30 %.

## Kill / resume
`kill -TERM <pid>` writes a checkpoint and exits. `bash scripts/gpu_launch.sh base` resumes at the same (epoch, batch).
`--resume hf` also pulls `last.pt` from the HF repo when the local disk is fresh.
