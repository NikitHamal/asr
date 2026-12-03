# `--extra` / `--extra_w` sweep — results so far (held-out only, decontaminated)

Pick rule (`scripts/tlm_pick.py`): max mean(human_ne top-1, unseen_ne top-1) on the held-out sets, guard: Byakaran bench top-1 must not drop > 3 pts vs the extra-free control.
All 21,950 held-out words stay banned from the 431,263-row mix. Same seed (0), 40 epochs, 1.89 M params.

| run | extra mix | w | human_ne top-1 / top-3 / CER | unseen_ne top-1 / top-3 | Byakaran top-1 | score |
|---|---|---|---|---|---|---|
| `rom00` control | – | – | 0.5357 / 0.709 / 0.1287 | 0.7109 / 0.8394 | 0.8381 | 0.6233 |
| `rom02` | first mix | 0.2 | 0.5364 / 0.718 / 0.1261 | 0.7170 / 0.8347 | 0.8201 | **0.6267** |
| `cl02` | 2nd-pass clean mix | 0.2 | 0.5330 / 0.712 / 0.1287 | 0.7059 / 0.8258 | 0.8453 | 0.6195 |
| `cl03` | 2nd-pass clean mix | 0.3 | 0.5431 / 0.718 / 0.1253 | 0.7020 / 0.8232 | 0.8309 | 0.6226 |
| `cl04` | 2nd-pass clean mix | 0.4 | pending (OOM-killed twice while the shared GPU was full; auto-retries when ≥ 8 GB free) | | | |

**Honest reading:** every score is within ≈ ±0.5 pt of the control — well inside single-seed noise for ~2.8 k human test words. The extra Romanized
corpora (mostly machine-romanised Wikipedia) give at most a ~0.3-pt / −0.3-pt-CER nudge and nothing is promoted on this evidence. The 1.9 M model is
limited by spelling ambiguity (single reference), not by data volume. Seeds {1,2} would be needed before claiming even the small `rom02` edge.
Production weights are therefore **unchanged** (no regression risk to the shipped dual-core engine).

---
## Seed study (3 seeds each, 1.89 M model, 40 epochs, held-out + decontaminated sets only)

| config | seed 0 / 1 / 2: human_ne top-1 | mean (sd) | unseen_ne top-1 (mean) | human_ne CER |
|---|---|---|---|---|
| control (no `--extra`) | 0.5357 / 0.5360 / 0.5374 | **0.5364** (0.0008) | **0.7077** | 0.1287 / 0.1298 / 0.1317 |
| clean mix, `--extra_w 0.3` | 0.5431 / 0.5362 / 0.5330 | 0.5374 (0.0042) | 0.7053 | 0.1253 / 0.1283 / 0.1292 |

**Verdict (negative, kept honest):** across seeds the 431,263-pair clean Romanized mix does **not** measurably beat the extra-free control
(Δ human top-1 = +0.1 pt, well inside the seed sd of 0.4 pt; Δ unseen top-1 = −0.2 pt; Δ CER ≈ −0.1 pt within noise). The earlier single-seed
`cl03`/`rom02` "edge" was seed noise. The mix is machine-romanised text, so it adds spelling mass but no new *informal* spellings; the 1.9 M model is limited by
single-reference spelling ambiguity. **Production TLM weights unchanged.** The d192/enc4 capacity check (control vs w=0.2/0.3) is still running; it is the
only remaining way the mix could help (more capacity to absorb it) and will be reported in `/work/tlm/eval/PICK_ALL.json` when done.
Leak status: all 21,950 held-out words remain banned from the mix; no held-out text used for picking other than via `scripts/tlm_pick.py`'s rule.
