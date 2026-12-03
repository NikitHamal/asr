#!/usr/bin/env python3
"""Re-decode the 30 dashboard clips (with MMS/Whisper baselines) with the shipped Shrota-Pro int8 ONNX + pruned LM -> /work/release/pro_samples.json"""
import base64, gzip, io, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
ROOT = Path("/work/Shrota"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pro_release import CharPieces
from web_release import PrunedLM
from shrota3.decode import beam_search
from shrota3.romanize import Romanizer
from shrota3.w2v_fbank import GPUFbank
from transformers import AutoFeatureExtractor
import onnxruntime as ort
rel = Path(sys.argv[1] if len(sys.argv) > 1 else "/work/release/pro")
ev = json.load(open(rel / "lm_eval.json")); alpha, beta = ev["alpha"], ev["beta"]
chars = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "/work/export/pro/chars.json"))
tok = CharPieces(chars)
lm = PrunedLM(json.load(gzip.open(rel / "lm.json.gz")))
fb = GPUFbank(AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0"), torch.device("cpu"))
so = ort.SessionOptions(); so.intra_op_num_threads = 8
sess = ort.InferenceSession(str(rel / "model.int8.onnx"), so, providers=["CPUExecutionProvider"])
rs, rc = Romanizer("standard"), Romanizer("casual")
out = []
for x in json.load(open("/work/runs/samples.json")):
    w, sr = sf.read(io.BytesIO(base64.b64decode(x["wav_b64"])), dtype="float32"); assert sr == 16000
    f, _ = fb([w]); lp = sess.run(None, {"feats": f.numpy()})[0][0]
    g = tok.decode(tok.collapse(lp.argmax(-1).tolist())); b = beam_search(lp, tok, lm, alpha, beta, 16)
    y = dict(x); y.update(deva=b, deva_greedy=g, roman=rs(b), roman_casual=rc(b)); out.append(y)
json.dump(out, open("/work/release/pro_samples.json", "w"), ensure_ascii=False)
print("wrote", len(out))
