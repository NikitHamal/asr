"""ONNX export (opset 17) + MatMul-only dynamic INT8 + PyTorch/ORT parity + CPU latency benchmark.

    python -m shrota3.export --ckpt runs/base/best.pt --out export/base

Conv/ConvInteger is deliberately NOT quantised: only MatMul weights go to INT8, so the graph runs on
onnxruntime-web (WASM), XNNPACK and NNAPI without unsupported ops.  Input is log-mel *after* CMVN
(B=1, T, 80); output is log-softmax posteriors (1, T/4, V).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from shrota3.model import ShrotaCTC, ModelConfig


class Wrapper(nn.Module):
    def __init__(self, m: ShrotaCTC):
        super().__init__()
        self.m = m

    def forward(self, feats):
        logits, _, _ = self.m(feats)
        return torch.log_softmax(logits, -1)


def load_model(ckpt: str, device="cpu", sdpa=True) -> ShrotaCTC:
    s = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(s["model_cfg"])
    cfg.use_sdpa = sdpa
    m = ShrotaCTC(cfg)
    m.load_state_dict(s["ema"] if "ema" in s else s["model"])
    return m.eval()


def export(m: ShrotaCTC, out_dir: str, name="shrota3", T=400, int8=True) -> dict:
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m.cfg.use_sdpa = False
    for mod in m.modules():
        if hasattr(mod, "use_sdpa"):
            mod.use_sdpa = False
    w = Wrapper(m).eval()
    x = torch.randn(1, T, m.cfg.n_mels)
    fp32 = out / f"{name}_fp32.onnx"
    torch.onnx.export(w, (x,), str(fp32), input_names=["feats"], output_names=["logp"], opset_version=17,
                      dynamic_axes={"feats": {1: "T"}, "logp": {1: "T4"}}, dynamo=False)
    info = {"params_M": round(m.n_params() / 1e6, 3), "fp32_MB": round(fp32.stat().st_size / 1e6, 2)}
    paths = {"fp32": str(fp32)}
    if int8:
        q = out / f"{name}_int8.onnx"
        quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
        info["int8_MB"] = round(q.stat().st_size / 1e6, 2)
        paths["int8"] = str(q)
    # parity + latency on a fresh 6 s input
    xt = torch.randn(1, 600, m.cfg.n_mels)
    with torch.no_grad():
        ref = w(xt).numpy()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    for k, p in paths.items():
        sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        got = sess.run(None, {"feats": xt.numpy()})[0]
        t0 = time.time()
        for _ in range(5):
            sess.run(None, {"feats": xt.numpy()})
        rtf = (time.time() - t0) / 5 / 6.0
        rel = ref > -15.0   # log-probs below -15 (p < 3e-7) never influence decoding; float32 noise there is meaningless
        info[k] = {"max_abs_diff": float(np.abs(got - ref).max()),
                   "max_abs_diff_logp_gt_m15": float(np.abs(got - ref)[rel].max()) if rel.any() else 0.0,
                   "max_abs_diff_prob": float(np.abs(np.exp(got) - np.exp(ref)).max()),
                   "argmax_agree_pct": round(float((got.argmax(-1) == ref.argmax(-1)).mean() * 100), 2),
                   "rtf_1thread": round(rtf, 4)}
        ops = {n.op_type for n in __import__("onnx").load(p).graph.node}
        info[k]["has_ConvInteger"] = "ConvInteger" in ops
    json.dump(info, open(out / f"{name}_export.json", "w"), indent=1)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="shrota3")
    a = ap.parse_args()
    print(json.dumps(export(load_model(a.ckpt, sdpa=False), a.out, a.name), indent=1))
