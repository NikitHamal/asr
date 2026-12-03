#!/usr/bin/env python3
"""w2v-BERT-2.0 CTC tooling (re-written after the sprint-6 box loss; everything is committed this time).

  prune   --ckpt teacher.pt --layers 16 --out init.pt        keep N evenly spaced encoder layers of a fine-tuned teacher
  export  --ckpt model.pt --out DIR [--no-int8]              fp32 + int8 ONNX for the browser (no ConvInteger anywhere)
  fbank   --out fbank.json                                   front-end constants for web_frontend_pro/js/fbank_w2v.js

ONNX I/O: feats [1, T, 160] (80-mel x 2-frame stacking, per-utterance normalised)  ->  logp [1, T', V] (log-softmax).
Surgery for int8: every Conv1d with kernel 1 (conformer point-wise convs) and the two stride-2/k=3 adapter convs are replaced by
mathematically identical Linear layers so dynamic quantisation yields MatMulInteger only. Depth-wise convs stay fp32 (tiny).
"""
from __future__ import annotations
import argparse, base64, json, re, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def prune(ckpt, n, out):
    s = torch.load(ckpt, map_location="cpu", weights_only=False)
    L = s.get("n_layers") or 24
    keep = sorted({int(round(x)) for x in np.linspace(0, L - 1, n)})
    assert len(keep) == n, keep
    pat = re.compile(r"^(wav2vec2_bert\.encoder\.layers\.)(\d+)(\..*)$")
    new = {}
    for k, v in s["model"].items():
        m = pat.match(k)
        if m:
            i = int(m.group(2))
            if i in keep:
                new[f"{m.group(1)}{keep.index(i)}{m.group(3)}"] = v
        else:
            new[k] = v
    torch.save({"model": new, "chars": s["chars"], "step": 0, "n_layers": n, "kept": keep}, out)
    print(f"[prune] {L} -> {n} layers kept {keep}")


class LinK1(nn.Module):
    """Conv1d(k=1) as Linear. in/out [B, C, T]."""
    def __init__(self, c: nn.Conv1d):
        super().__init__()
        self.lin = nn.Linear(c.in_channels, c.out_channels, bias=c.bias is not None)
        self.lin.weight.data = c.weight.data[:, :, 0].clone()
        if c.bias is not None:
            self.lin.bias.data = c.bias.data.clone()

    def forward(self, x):
        return self.lin(x.transpose(1, 2)).transpose(1, 2)


class LinStride(nn.Module):
    """Conv1d(k, stride, padding) as unfold + Linear. in [B, C, T] -> out [B, Cout, T']."""
    def __init__(self, c: nn.Conv1d):
        super().__init__()
        self.k, self.s, self.p = c.kernel_size[0], c.stride[0], c.padding[0]
        self.lin = nn.Linear(c.in_channels * self.k, c.out_channels)
        self.lin.weight.data = c.weight.data.permute(0, 2, 1).reshape(c.out_channels, -1).clone()
        self.lin.bias.data = c.bias.data.clone()

    def forward(self, x):
        x = nn.functional.pad(x.transpose(1, 2), (0, 0, self.p, self.p))            # [B, T+2p, C]
        T = x.shape[1]
        n = (T - self.k) // self.s + 1
        cols = [x[:, i: i + self.s * (n - 1) + 1: self.s] for i in range(self.k)]   # each [B, n, C]
        return self.lin(torch.cat(cols, -1)).transpose(1, 2)


def surgery(model):
    n1 = n2 = 0
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Conv1d) and ch.groups == 1:
                if ch.kernel_size[0] == 1 and ch.stride[0] == 1:
                    setattr(mod, cn, LinK1(ch)); n1 += 1
                elif ch.stride[0] > 1:
                    setattr(mod, cn, LinStride(ch)); n2 += 1
    return n1, n2


class Wrap(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, feats):
        return self.m(input_features=feats).logits.float().log_softmax(-1)


def load_ckpt_model(ckpt, device="cpu"):
    from teacher_w2vbert_ctc import load_model
    s = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = load_model(len(s["chars"]), torch.device(device), num_hidden_layers=s.get("n_layers"))
    r = m.load_state_dict(s["model"], strict=False)
    assert all("masked_spec_embed" in k for k in r.missing_keys) and all("masked_spec_embed" in k for k in r.unexpected_keys), r
    return m.eval(), s["chars"]


def export(ckpt, out, int8=True):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    m, chars = load_ckpt_model(ckpt)
    x = torch.randn(1, 300, 160)
    with torch.no_grad():
        ref = Wrap(m)(x)
    n1, n2 = surgery(m)
    w = Wrap(m).eval()
    with torch.no_grad():
        d = (w(x) - ref).abs().max().item()
    print(f"[surgery] k1 convs {n1}, stride convs {n2}; torch max|d| after surgery = {d:.2e}")
    assert d < 1e-3
    fp = out / "model.fp32.onnx"
    torch.onnx.export(w, (x,), str(fp), input_names=["feats"], output_names=["logp"], opset_version=17, dynamo=False,
                      dynamic_axes={"feats": {1: "T"}, "logp": {1: "T2"}})
    import onnxruntime as ort
    s = ort.InferenceSession(str(fp), providers=["CPUExecutionProvider"])
    x2 = torch.randn(1, 777, 160)
    with torch.no_grad():
        r2 = Wrap(m)(x2).numpy()
    o = s.run(None, {"feats": x2.numpy()})[0]
    par = float(np.abs(o - r2).max())
    print(f"[onnx fp32] parity max|d| vs torch = {par:.2e} shapes {o.shape}")
    json.dump(chars, open(out / "chars.json", "w"), ensure_ascii=False)
    info = {"fp32_parity": par, "chars": len(chars)}
    if int8:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        ip = out / "model.int8.onnx"
        quantize_dynamic(str(fp), str(ip), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], per_channel=True)
        import onnx
        ops = {n.op_type for n in onnx.load(str(ip), load_external_data=False).graph.node}
        assert "ConvInteger" not in ops, "ConvInteger present"
        s8 = ort.InferenceSession(str(ip), providers=["CPUExecutionProvider"])
        o8 = s8.run(None, {"feats": x2.numpy()})[0]
        info.update(int8_mb=round(ip.stat().st_size / 1e6, 1), int8_argmax_agree=float((o8.argmax(-1) == o.argmax(-1)).mean()),
                    int8_ops_integer="MatMulInteger" in ops)
        print("[onnx int8]", info)
    json.dump(info, open(out / "export_info.json", "w"))


def fbank(out):
    from transformers import AutoFeatureExtractor
    fx = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    b = lambda a: base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()
    d = dict(n_fft=512, n_mel=80, frame=400, hop=160, stride=2, preemph=0.97, mel_floor=1.192092955078125e-07,
             window=b(fx.window), mel=b(fx.mel_filters))
    json.dump(d, open(out, "w"))
    print("[fbank] wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prune", "export", "fbank"])
    ap.add_argument("--ckpt"); ap.add_argument("--out", required=True); ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--no-int8", action="store_true")
    a = ap.parse_args()
    {"prune": lambda: prune(a.ckpt, a.layers, a.out), "export": lambda: export(a.ckpt, a.out, not a.no_int8), "fbank": lambda: fbank(a.out)}[a.cmd]()
