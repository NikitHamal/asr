"""Live MoLab cards for the GPU sprint (read-only; reads /work files, never signals a process).

Cards: header (GPU/VRAM/PIDs/heartbeat) · Shrota curves (tiny/base/teacher: loss, dev WER, dev CER, non-blank rate) ·
TransliterationLM sweep · baselines vs Shrota on the frozen test sets · playable unseen test audio (GT | Devanagari |
Romanized | baseline) · leak-check + ONNX INT8 scorecard.
"""
from __future__ import annotations
import glob
import html
import json
import os
import re
import subprocess
import time

R = "/work/runs"
CACHE = "/work/shrota3/cache"
CSS = ("<style>.g{font:13px system-ui;border:1px solid #d0d7de;border-radius:8px;padding:10px 14px;margin:6px 0}.g h3{margin:0 0 6px;font-size:14px}"
       ".g table{border-collapse:collapse}.g td,.g th{padding:2px 10px;text-align:left;border-bottom:1px solid #eee;vertical-align:top}"
       ".ok{color:#1a7f37;font-weight:600}.bad{color:#cf222e;font-weight:600}.mut{color:#656d76}.bar{background:#eee;border-radius:4px;height:8px;width:220px;display:inline-block}"
       ".bar>i{display:block;height:8px;border-radius:4px;background:#2da44e}</style>")
COL = ["#0969da", "#cf222e", "#1a7f37", "#9a6700", "#8250df", "#bf3989"]


def _j(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {} if d is None else d


def _rows(p):
    try:
        return [json.loads(l) for l in open(p, encoding="utf-8", errors="replace") if l.strip().startswith("{")]
    except Exception:
        return []


def _box(t, b):
    return f"{CSS}<div class='g'><h3>{html.escape(t)}</h3>{b}</div>"


def _sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, encoding="utf-8", errors="replace", timeout=10).stdout.strip()
    except Exception:
        return ""


def svg(series: dict, title: str, w=330, h=150, logy=False):
    import math
    pts = [(x, y) for s in series.values() for x, y in s if y is not None and math.isfinite(y)]
    if not pts:
        return f"<div class='mut' style='display:inline-block;width:{w}px'>{html.escape(title)}: no data yet</div>"
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    f = (lambda v: math.log10(max(v, 1e-6))) if logy else (lambda v: v)
    x0, x1, y0, y1 = min(xs), max(xs) or 1, min(map(f, ys)), max(map(f, ys))
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1e-3
    P = 34
    sx = lambda x: P + (x - x0) / (x1 - x0) * (w - P - 6)
    sy = lambda y: h - 18 - (f(y) - y0) / (y1 - y0) * (h - 30)
    out = [f"<svg width='{w}' height='{h}' style='background:#fff;border:1px solid #eee;margin:2px'>",
           f"<text x='{P}' y='11' font-size='11' font-weight='600'>{html.escape(title)}</text>"]
    for i, (n, s) in enumerate(series.items()):
        s = [(x, y) for x, y in s if y is not None and math.isfinite(y)]
        if len(s) > 400:
            s = s[:: len(s) // 400 + 1] + [s[-1]]
        if s:
            out.append(f"<polyline fill='none' stroke='{COL[i % 6]}' stroke-width='1.5' points='" + " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s) + "'/>")
            out.append(f"<text x='{w - 6}' y='{14 + 11 * i}' font-size='10' text-anchor='end' fill='{COL[i % 6]}'>{html.escape(n)} {s[-1][1]:.3g}</text>")
    out.append(f"<text x='2' y='{sy(max(ys)) + 3:.0f}' font-size='9'>{max(ys):.3g}</text><text x='2' y='{sy(min(ys)) + 3:.0f}' font-size='9'>{min(ys):.3g}</text>")
    out.append(f"<text x='{P}' y='{h - 3}' font-size='9'>step {x0:.0f}</text><text x='{w - 6}' y='{h - 3}' font-size='9' text-anchor='end'>{x1:.0f}</text></svg>")
    return "".join(out)


def header():
    hb = _sh("cat /work/heartbeat")
    age = int(time.time() - int(hb)) if hb.isdigit() else -1
    g = _sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader")
    pids = _sh("ps -eo pid,etime,pcpu,args --sort=-pcpu | grep -E '[s]hrota3.train|[t]eacher_w2vbert|[m]odel/train.py|[b]ench_fair|[d]istill|[k]eepalive|[e]xtract_teacher|[t]une_lm|[m]odel/evaluate' | grep -v grep | awk '{print $1\" (\"$2\") \"$4\" \"$5\" \"$6\" \"$7}' | head -8")
    ok = 0 <= age < 150
    body = (f"<span class='{'ok' if ok else 'bad'}'>{'✔' if ok else '✘'} keep-alive heartbeat {age}s ago</span> · GPU: {html.escape(g)} · {time.strftime('%H:%M:%S UTC', time.gmtime())}"
            f"<pre style='margin:4px 0;font-size:11px'>{html.escape(pids)}</pre>")
    return _box("Shrota v3 + TransliterationLM — GPU sprint (RTX PRO 6000 96 GB)", body)


def _prog(step, tot, t0, now):
    pct = 100 * step / max(tot, 1)
    el = now - t0
    eta = el / max(step, 1) * (tot - step) / 60 if step else 0
    return f"<span class='bar'><i style='width:{pct:.0f}%'></i></span> {step:,}/{tot:,} ({pct:.0f}%) ETA {eta:.0f} min"


def _student(name):
    m = _rows(f"{R}/{name}/metrics.jsonl")
    cfg = _j(f"{R}/{name}/config.json")
    tr = [r for r in m if "loss" in r]
    ev = [r for r in m if "eval" in r]
    if not tr and not ev:
        return ""
    last = tr[-1] if tr else {}
    tot = cfg.get("max_steps", 1)
    # t0 estimate from audio_h_per_h
    s = {"train CTC": [(r["step"], r.get("ctc")) for r in tr], "InterCTC": [(r["step"], r.get("inter")) for r in tr]}
    wer = {f"{k} full": [(r["step"], r["eval"][k]["full"]["wer"]) for r in ev if k in r["eval"]] for k in ("dev_slr54", "dev_fleurs")}
    wer.update({"slr54 320ms": [(r["step"], r["eval"]["dev_slr54"]["stream320ms"]["wer"]) for r in ev if "dev_slr54" in r["eval"]]})
    cer = {k: [(r["step"], r["eval"][k]["full"]["cer"]) for r in ev if k in r["eval"]] for k in ("dev_slr54", "dev_fleurs")}
    nb = {k: [(r["step"], r["eval"][k]["full"].get("nonblank_rate")) for r in ev if k in r["eval"]] for k in ("dev_slr54", "dev_fleurs")}
    pr = _prog(last.get("step", 0), tot, (m[0]["t"] if m else time.time()), (m[-1]["t"] if m else time.time())) if last else ""
    best = min((r["dev_wer"] for r in ev), default=None)
    return (f"<h4 style='margin:8px 0 2px'>{name} <span class='mut'>({cfg.get('preset')}) lr {last.get('lr')} gnorm {last.get('gnorm')} "
            f"{last.get('audio_h_per_h')} audio-h/h · best dev WER {best}</span></h4>{pr}<br>"
            + svg(s, "loss", logy=True) + svg(wer, "dev WER %") + svg(cer, "dev CER %") + svg(nb, "non-blank emission rate"))


def card_shrota():
    body = "".join(_student(n) for n in ("base_kd", "tiny_kd", "tiny", "base", "small", "large")) or "<span class='mut'>no student run yet</span>"
    tl = [l for l in open("/work/logs/teacher.log", errors="replace")] if os.path.exists("/work/logs/teacher.log") else []
    tt = [(int(m.group(1)), float(m.group(2))) for l in tl for m in [re.match(r"\[teacher\] step=(\d+) loss=([\d.]+)", l)] if m]
    ev = []
    for l in tl:
        m = re.match(r"\[teacher eval step=(\d+)\] (\{.*\})", l)
        if m:
            try:
                ev.append((int(m.group(1)), json.loads(m.group(2))))
            except Exception:
                pass
    tw = {k: [(s, d[k]["wer"]) for s, d in ev if k in d] for k in ("dev_slr54", "dev_fleurs")}
    tc = {k: [(s, d[k]["cer"]) for s, d in ev if k in d] for k in ("dev_slr54", "dev_fleurs")}
    body += (f"<h4 style='margin:8px 0 2px'>teacher w2v-BERT-2.0 (580 M) <span class='mut'>step {tt[-1][0] if tt else 0}/12000</span></h4>"
             + svg({"loss": tt}, "teacher loss", logy=True) + svg(tw, "teacher dev WER %") + svg(tc, "teacher dev CER %"))
    return _box("Shrota — live training / validation curves", body)


def card_tlm():
    rows = []
    for d in sorted(glob.glob("/work/tlm/runs/m*_*")):
        n = os.path.basename(d)
        m = _rows(f"{d}/metrics.jsonl")
        ev = [r for r in m if "val_acc" in r]
        pg = _j(f"{d}/progress.json")
        e = _j(f"/work/tlm/eval/{n}.json")
        last = ev[-1] if ev else {}
        rows.append(f"<tr><td>{n}</td><td>{last.get('epoch', '-')}/40</td><td>{pg.get('total_steps', '')}</td>"
                    f"<td>{last.get('val_human_ne', 0):.4f}</td><td>{last.get('val_unseen_synth', 0):.4f}</td><td>{'✔ evaluated' if e else '…'}</td></tr>")
    ch = {os.path.basename(d): [(r["epoch"], r["val_human_ne"]) for r in _rows(f"{d}/metrics.jsonl") if "val_acc" in r] for d in sorted(glob.glob("/work/tlm/runs/m*_*"))}
    body = ("<table><tr><th>run</th><th>epoch</th><th>steps</th><th>val human-ne top1</th><th>val unseen-synth</th><th>test eval</th></tr>" + "".join(rows) + "</table>"
            + svg(ch, "val_human_ne top-1 vs epoch", w=420))
    return _box("TransliterationLM — romanized extra-data sweep (431k pairs)", body)


def card_baselines():
    b = _j(f"{R}/baselines/baselines_v3.json")
    s = _j(f"{R}/shrota_test.json")
    for f in sorted(glob.glob(f"{R}/lm_tune_*.json")):
        t = _j(f).get("test", {})
        nm = os.path.basename(f)[8:-5]
        s[f"Shrota {nm} greedy"] = {sp: v["greedy"] for sp, v in t.items()}
        s[f"Shrota {nm} + 3-gram LM beam"] = {sp: v["beam_lm"] for sp, v in t.items()}
    rows = []
    for name, d in {**b, **s}.items():
        c = [f"{d[sp]['wer']:.1f} / {d[sp]['cer']:.1f}" if sp in d else "-" for sp in ("test_slr54", "test_fleurs", "test_cv17")]
        rows.append(f"<tr><td>{html.escape(name)}</td>" + "".join(f"<td>{x}</td>" for x in c) + "</tr>")
    body = ("<table><tr><th>system (greedy)</th><th>test_slr54 WER/CER</th><th>test_fleurs WER/CER</th><th>test_cv17 WER/CER</th></tr>" + "".join(rows) + "</table>"
            "<p class='mut'>Frozen, speaker+sentence-disjoint test sets · same normaliser & metric for every system · Whisper forced to ne, loop-guarded.</p>")
    return _box("Fair frozen-test benchmark (apples-to-apples)", body)


def _wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for k, hw in enumerate(h, 1):
            prev, d[k] = d[k], min(d[k] + 1, d[k - 1] + 1, prev + (rw != hw))
    return 100.0 * d[len(h)] / len(r)


def _wcell(ref, hyp):
    w = _wer(ref, hyp)
    c = "ok" if w <= 20 else ("mut" if w <= 50 else "bad")
    return f"{html.escape(hyp)}<br><span class='{c}'>WER {w:.0f}%</span>"


SAMPLE_SPLITS = ["all", "test_fleurs", "test_slr54", "test_cv17"]
SAMPLE_PER_PAGE = 6


def samples_meta():
    s = _j(f"{R}/samples.json", [])
    return {"n": len(s), "per": SAMPLE_PER_PAGE, "pages": max(1, -(-len(s) // SAMPLE_PER_PAGE)), "mtime": os.path.getmtime(f"{R}/samples.json") if s else 0}


def card_samples(split="all", page=1, per=SAMPLE_PER_PAGE):
    """Playable unseen-test clips. Only the visible page embeds audio, and the notebook cell must NOT depend on the 10 s
    refresh (that would re-create the <audio> elements and cut playback)."""
    allr = _j(f"{R}/samples.json", [])
    if not allr:
        return _box("Unseen test clips", "<span class='mut'>samples.json not generated yet (scripts/make_samples.py)</span>")
    s = [x for x in allr if split in ("all", None) or x["split"] == split]
    names = list((allr[0].get("baselines") or {allr[0].get("baseline_name", "baseline"): 0}).keys())
    npages = max(1, -(-len(s) // per)); page = min(max(1, int(page)), npages)
    view = s[(page - 1) * per: page * per]
    # honest aggregate over *every* clip in the filtered pool (not only the visible page)
    def agg(get):
        v = [_wer(x["ref"], get(x)) for x in s]
        return f"{sum(v) / len(v):.1f}" if v else "-"
    summ = (f"<p class='mut'>{len(s)} unseen frozen-test clips ({html.escape(str(split))}) · page {page}/{npages} · mean per-clip WER: "
            f"<b>Shrota {agg(lambda x: x['deva'])}</b>" + "".join(f" · {html.escape(n)} {agg(lambda x, n=n: (x.get('baselines') or {}).get(n, ''))}" for n in names)
            + " (small-sample view; the frozen-test table is the benchmark)</p>")
    rows = ""
    for x in view:
        bl = x.get("baselines") or {names[0]: x.get("baseline", "")}
        rows += (f"<tr><td>{html.escape(x['split'])}<br><audio controls preload='none' src='data:audio/wav;base64,{x['wav_b64']}' style='width:210px'></audio></td>"
                 f"<td>{html.escape(x['ref'])}</td><td>{_wcell(x['ref'], x['deva'])}</td>"
                 f"<td>{html.escape(x['roman'])}<br><span class='mut'>casual: {html.escape(x.get('roman_casual', ''))}</span></td>"
                 + "".join(f"<td>{_wcell(x['ref'], bl.get(n, '')[:240])}</td>" for n in names) + "</tr>")
    hdr = "".join(f"<th>{html.escape(n)}</th>" for n in names)
    return _box("Unseen test audio: Ground Truth | Shrota Devanagari | Shrota Romanized (standard / casual) | Baselines",
                summ + f"<table><tr><th>clip</th><th>Ground truth</th><th>Shrota Devanagari</th><th>Shrota Romanized</th>{hdr}</tr>{rows}</table>")


def card_scorecard():
    a = _j(f"{CACHE}/data_audit.json").get("leak_checks", {})
    ok = bool(a) and all(v == 0 for v in a.values())
    lk = f"<span class='{'ok' if ok else 'bad'}'>{'✔' if ok else '✘'} leak checks: {sum(a.values()) if a else '?'} violations across {len(a)} gates</span> " + html.escape(json.dumps(a))
    ex = []
    for p in sorted(glob.glob("/work/export/*/*_export.json")):
        d = _j(p)
        ex.append(f"<tr><td>{html.escape(p.split('/')[-2])}</td><td>{d.get('params_M')} M</td><td>{d.get('fp32_MB')}</td><td>{d.get('int8_MB')}</td>"
                  f"<td>{d.get('fp32', {}).get('max_abs_diff', 0):.2e}</td><td>{d.get('int8', {}).get('rtf_1thread')}</td><td>{d.get('int8', {}).get('has_ConvInteger')}</td></tr>")
    t = ("<table><tr><th>model</th><th>params</th><th>FP32 MB</th><th>INT8 MB</th><th>FP32 parity max|Δ|</th><th>INT8 RTF 1-thread</th><th>ConvInteger</th></tr>" + "".join(ex) + "</table>") if ex else "<span class='mut'>no ONNX export yet</span>"
    return _box("Leak-check & ONNX INT8 scorecard", lk + "<br>" + t)


def card_ablation():
    """KD ablation: same tiny architecture/optimiser, with vs without teacher distillation (+ base), dev WER vs step."""
    ser, rows = {}, []
    for n in ("tiny", "tiny_kd", "base", "base_kd"):
        ev = [r for r in _rows(f"{R}/{n}/metrics.jsonl") if "eval" in r]
        if ev:
            ser[n] = [(r["step"], r["dev_wer"]) for r in ev]
            rows.append(f"<tr><td>{n}</td><td>{ev[-1]['step']}</td><td>{ev[-1]['dev_wer']:.2f}</td><td>{min(r['dev_wer'] for r in ev):.2f}</td></tr>")
    kd = _j("/work/shrota3/cache/kd/kd_index.json")
    ex = _sh("tail -n1 /work/logs/kd_extract.log")
    info = (f"teacher targets: step {kd.get('teacher_step')} · {len(kd.get('items', {})):,} clips" if kd else f"teacher-target extraction: {html.escape(ex)}")
    body = (f"<p class='mut'>{info} · targets only from the <b>train</b> split (dev/test never touched)</p>"
            + svg(ser, "mean dev WER % vs step (tiny vs tiny+KD vs base)", w=520, h=180)
            + "<table><tr><th>run</th><th>last step</th><th>last dev WER</th><th>best dev WER</th></tr>" + "".join(rows) + "</table>")
    return _box("Teacher distillation ablation (w2v-BERT-2.0 → Shrota-Tiny)", body)


def card_lm():
    out = []
    for f in sorted(glob.glob(f"{R}/lm_tune_*.json")):
        d = _j(f)
        g = d.get("dev_grid", {})
        top = sorted(g.items(), key=lambda kv: kv[1]["wer"])[:6]
        t = "".join(f"<tr><td>{html.escape(sp)}</td><td>{v['greedy']['wer']}</td><td>{v['beam_lm']['wer']}</td><td>{v['greedy']['cer']}</td><td>{v['beam_lm']['cer']}</td></tr>" for sp, v in d.get("test", {}).items())
        out.append(f"<h4>{html.escape(os.path.basename(f))}</h4><p class='mut'>dev greedy WER {d.get('dev_greedy', {}).get('wer')} · chosen (dev only) {html.escape(json.dumps(d.get('chosen', {})))}</p>"
                   f"<table><tr><th>frozen test</th><th>greedy WER</th><th>beam+LM WER</th><th>greedy CER</th><th>beam+LM CER</th></tr>{t}</table>"
                   f"<p class='mut'>top dev grid: {html.escape(', '.join(f'a/b={k}: {v[chr(119)+chr(101)+chr(114)]}' for k, v in top))}</p>")
    return _box("CTC beam search + 3-gram Nepali LM shallow fusion (tuned on dev only)", "".join(out) or "<span class='mut'>not run yet</span>")
