"""Live MoLab cards for the Shrota v3 / TransliterationLM CPU-first campaign (read-only; reads /work files)."""
from __future__ import annotations
import glob
import html
import json
import os
import time

W = "/work/shrota3"
TLM = "/work/tlm/romanized_ne"
CSS = ("<style>.s3{font:13px system-ui;border:1px solid #d0d7de;border-radius:8px;padding:10px 14px;margin:6px 0}"
       ".s3 h3{margin:0 0 6px;font-size:14px}.s3 table{border-collapse:collapse}.s3 td,.s3 th{padding:2px 10px;text-align:left;border-bottom:1px solid #eee}"
       ".ok{color:#1a7f37;font-weight:600}.bad{color:#cf222e;font-weight:600}.warn{color:#9a6700;font-weight:600}.mut{color:#656d76}</style>")


def _j(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d if d is not None else {}


def _tail_jsonl(p, key=None, n=1):
    try:
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if key is None or key in r]
        return rows[-n:]
    except Exception:
        return []


def _box(title, body):
    return f"{CSS}<div class='s3'><h3>{html.escape(title)}</h3>{body}</div>"


def _b(ok, t):
    return f"<span class='{'ok' if ok else 'bad'}'>{'✔' if ok else '✘'} {html.escape(t)}</span>"


def header():
    return _box("Shrota v3 + TransliterationLM — CPU-first campaign", f"<span class='mut'>refreshed {time.strftime('%H:%M:%S UTC', time.gmtime())} · 20 cores / 160 GB · keep-alive: /work/ka.py (30 s heartbeat)</span>")


def card_audit():
    a = _j(f"{W}/cache/data_audit.json")
    pr = _j(f"{W}/cache/prep_report.json")
    t = _j(AUD := f"{TLM}/AUDIT.json")
    rows = "".join(f"<tr><td>{k}</td><td>{v['clips']:,}</td><td>{v['hours']}</td><td>{v['speakers']}</td><td>{v['unique_texts']:,}</td></tr>" for k, v in a.get("splits", {}).items())
    lk = a.get("leak_checks", {})
    leaks = _b(bool(lk) and all(v == 0 for v in lk.values()), f"leak gates {sum(lk.values()) if lk else '?'} violations")
    v512 = pr.get("vocab", {}).get("512", {})
    mix = t.get("mix", {})
    body = (f"{leaks} · SLR54 unique-sentence ratio <b>{a.get('slr54_unique_text_ratio', '?')}</b> · decode failures {a.get('slr54_decode_failures', '?')}"
            f"<table><tr><th>split</th><th>clips</th><th>hours</th><th>spk</th><th>unique texts</th></tr>{rows}</table>"
            f"<p>SPM-512: {v512.get('tokens_per_sec', '?')} tok/s · frames/token {v512.get('frames_per_token_mean', '?')} (p05 {v512.get('frames_per_token_p05', '?')}) · CTC-infeasible {v512.get('ctc_infeasible_pct', '?')} %</p>"
            f"<p><b>TransliterationLM romanized data:</b> {mix.get('mix_rows', '?'):,} clean pairs ({mix.get('banned_native_words', '?'):,} held-out words banned) · rejected sources {len(t.get('rejected_sources', {}))}</p>"
            if mix else f"{leaks}<table>{rows}</table>")
    return _box("Dataset prep & repo audit (leak-free split)", body)


def card_experiments():
    out = []
    for run in sorted(glob.glob("/work/shrota3/runs/*/metrics.jsonl")):
        name = run.split("/")[-2]
        tr = _tail_jsonl(run, "loss")
        ev = _tail_jsonl(run, "eval")
        t = tr[-1] if tr else {}
        e = ev[-1] if ev else {}
        evs = "; ".join(f"{k}: WER {v['full']['wer']} / CER {v['full']['cer']} / stream {v['stream320ms']['wer']}" for k, v in e.get("eval", {}).items())
        age = int(time.time() - t.get("t", time.time())) if t else None
        live = "<span class='ok'>running</span>" if age is not None and age < 120 else "<span class='mut'>idle</span>"
        out.append(f"<tr><td>{name}</td><td>{live}</td><td>{t.get('step', '-')}</td><td>{t.get('loss', '-')}</td><td>{t.get('audio_h_per_h', '-')}</td><td>{html.escape(evs) or '-'}</td></tr>")
    ex = _j("/work/shrota3/export/overfit_tiny/tiny_overfit_export.json")
    exs = (f"tiny {ex['params_M']} M → fp32 {ex['fp32_MB']} MB / INT8 {ex['int8_MB']} MB · RTF(1 thr) {ex['int8']['rtf_1thread']} · "
           f"INT8 argmax agree {ex['int8']['argmax_agree_pct']} % · ConvInteger {ex['int8']['has_ConvInteger']}") if ex else "no export yet"
    tests = open("/work/shrota3/reports/tests.txt").read().strip() if os.path.exists("/work/shrota3/reports/tests.txt") else "not run"
    body = (f"<p>unit tests: <b>{html.escape(tests)}</b></p><table><tr><th>run</th><th>state</th><th>step</th><th>loss</th><th>audio-h/h</th><th>latest dev eval</th></tr>{''.join(out)}</table>"
            f"<p>ONNX/INT8 benchmark: {html.escape(exs)}</p>")
    return _box("CPU tests & experiments (overfit proof, mini-run, export)", body)


def card_gpu_ready():
    c = f"{W}/cache"
    chk = [
        ("leak-free cache + manifest", os.path.exists(f"{c}/manifest.jsonl")),
        ("CMVN + SentencePiece", os.path.exists(f"{c}/cmvn.json") and os.path.exists(f"{c}/spm512.model")),
        ("unit tests green", "passed" in (open("/work/shrota3/reports/tests.txt").read() if os.path.exists("/work/shrota3/reports/tests.txt") else "") and "failed" not in open("/work/shrota3/reports/tests.txt").read()),
        ("real-audio overfit WER 0.0", any(r.get("dev_wer") == 0.0 for r in _tail_jsonl("/work/shrota3/runs/overfit_real/metrics.jsonl", "eval", 20))),
        ("teacher (w2v-BERT) CPU smoke", os.path.exists("/work/shrota3/runs/teacher_smoke/last.pt")),
        ("ONNX INT8 parity", os.path.exists("/work/shrota3/export/overfit_tiny/tiny_overfit_export.json")),
        ("romanized-Nepali corpus built", os.path.exists(f"{TLM}/romanized_mix.tsv.gz")),
        ("one-command launcher", os.path.exists("/work/shrota3/repo/scripts/gpu_launch.sh")),
    ]
    items = "<br>".join(_b(ok, n) for n, ok in chk)
    blocker = "<p class='bad'>⚠ HF private storage quota is FULL (uploads rejected). Free space or choose a public repo before the GPU run — see plan/GPU_RUNBOOK.md</p>"
    score = sum(ok for _, ok in chk)
    return _box(f"GPU-readiness: {score}/{len(chk)}", items + blocker + "<p class='mut'>start: <code>bash scripts/gpu_launch.sh base</code></p>")
