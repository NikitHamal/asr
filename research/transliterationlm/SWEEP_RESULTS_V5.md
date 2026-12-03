# d192/enc4 (3.08 M params) clean-mix sweep — single seed (s0), held-out only

Mix = the audited 431k clean Romanized pairs; all 21,950 held-out words banned. Selection is on held-out numbers only.

| run | human_ne top-1 / top-3 / CER | unseen_ne top-1 / top-3 | byakaran bench top-1 / rerank | ne sentence WER |
|---|---|---|---|---|
| ctl (no extra) | 0.5367 / 0.7141 / 0.1289 | 0.7090 / 0.8398 | 0.8309 / 0.9137 | 0.2370 |
| `--extra_w 0.2` | 0.5389 / 0.7173 / 0.1272 | 0.7096 / 0.8310 | 0.8561 / 0.9173 | 0.2428 |
| `--extra_w 0.3` | **0.5431 / 0.7225 / 0.1242** | 0.7133 / 0.8314 | 0.8417 / 0.9101 | **0.2254** |

Reading: w=0.3 is +0.64 pp human_ne top-1 and −0.47 pp CER over control, but the 3-seed study on the 1.9 M model measured seed noise ≈ ±0.4 pp, and
unseen top-3 / bench rerank move the other way. This is **suggestive, not significant** (n=1 seed). Production weights are unchanged until a 3-seed
d192 study (ctl vs w=0.3) shows a gain beyond noise. JS product-engine parity: see `web/test_node.mjs` (345/347 sentences, 806/806 words).
