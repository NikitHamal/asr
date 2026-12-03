"""Clean MoLab dashboard (read-only). Four sections: NOW · SCOREBOARD · CURVES · SAMPLES. Reuses svg/_wer helpers from cards_gpu."""
from __future__ import annotations
import glob, html, json, os, re, subprocess, time
import cards_gpu as cg

LOG = "/work/logs/current.log"          # current main run (Shrota-Pro, 8-layer w2v-BERT, IndicVoices + clean corpus)
TOTAL = 9000
def _rd(p, d=""):
    try: return open(p).read().strip()
    except Exception: return d
def _plan():
    try: d = json.load(open("/work/release/plan.json"))
    except Exception: d = {}
    return [tuple(d[k]) for k in sorted(d, key=int)]
SCORE = "/work/release/scoreboard.json"
SAMPLES = "/work/release/pro_samples.json"
CSS = ("<style>.d{font:14px system-ui;color:#1f2328}.d h2{margin:14px 0 6px;font-size:17px}.d .card{border:1px solid #d0d7de;border-radius:10px;padding:12px 16px;margin:8px 0;background:#fff}"
       ".d table{border-collapse:collapse;width:100%}.d td,.d th{padding:5px 10px;text-align:left;border-bottom:1px solid #eaeef2;vertical-align:top}.d th{font-size:12px;color:#656d76;font-weight:600}"
       ".d .big{font-size:26px;font-weight:700}.d .mut{color:#656d76}.d .ok{color:#1a7f37;font-weight:600}.d .bad{color:#cf222e;font-weight:600}.d .warn{color:#9a6700;font-weight:600}"
       ".d .bar{background:#eaeef2;border-radius:6px;height:12px;width:100%;overflow:hidden}.d .bar i{display:block;height:12px;background:linear-gradient(90deg,#2da44e,#3fb950)}"
       ".d .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}.d .kpi{background:#f6f8fa;border-radius:8px;padding:8px 12px}.d .kpi b{display:block;font-size:20px}"
       ".d tr.best td{background:#dafbe1}.d tr.me td{font-weight:600}.d .tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:10px;background:#ddf4ff;color:#0969da}</style>")


def _sh(c, t=8):
    try:
        return subprocess.run(c, shell=True, capture_output=True, encoding="utf-8", errors="replace", timeout=t).stdout.strip()
    except Exception:
        return ""


def parse_log():
    tr, ev = [], []
    if not os.path.exists(LOG):
        return tr, ev
    for l in open(LOG, errors="replace"):
        m = re.match(r"\[teacher\] step=(\d+) loss=([\d.]+) gnorm=([\d.]+) lr=(\S+) bs=(\d+) ([\d.]+)min", l)
        if m:
            tr.append((int(m[1]), float(m[2]), float(m[6]), float(m[3])))
            continue
        m = re.match(r"\[teacher eval step=(\d+)\] (\{.*\})", l)
        if m:
            try:
                ev.append((int(m[1]), json.loads(m[2])))
            except Exception:
                pass
    return tr, ev


def now_card():
    global TOTAL
    TOTAL = int(_rd("/work/logs/current.total", "9000") or 9000)
    tr, ev = parse_log()
    hb = _sh("cat /work/heartbeat"); age = int(time.time() - int(hb)) if hb.isdigit() else -1
    g = _sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits").split(",")
    g = [x.strip() for x in g] + [""] * 5
    jobs = _sh("ps -eo pid,etime,args | grep -E '[t]eacher_w2vbert|[s]hrota3/train|[w]eb_release|[p]ro_release|[e]xport_w2v|[m]odel/train.py|[t]une_lm' | awk '!seen[$3 $4 $5]++{print $1" "$2" "$4" "$5" "$6}' | head -6")
    if tr:
        step, loss, mins, lr = tr[-1]
        rate = (tr[-1][0] - tr[max(0, len(tr) - 30)][0]) / max(1e-6, (tr[-1][2] - tr[max(0, len(tr) - 30)][2]))   # steps/min, recent
        eta = (TOTAL - step) / max(rate, 1e-6)
        pct = 100 * step / TOTAL
        prog = (f"<div class='bar'><i style='width:{pct:.1f}%'></i></div><p><b>{step:,}</b> / {TOTAL:,} steps ({pct:.0f}%) · {rate:.0f} steps/min · "
                f"<b>ETA {eta / 60:.1f} h</b> · loss {loss:.2f} · lr {lr:.1e}</p>")
    else:
        prog = "<p class='mut'>no training log yet</p>"
    best = ""
    if ev:
        s, d = ev[-1]
        best = " · ".join(f"{k.replace('dev_', '')} <b>{v['wer']:.1f}</b>% WER / {v['cer']:.1f}% CER" for k, v in d.items())
        best = f"<p>Latest validation (step {s}): {best}</p>"
    ok = 0 <= age < 150
    kp = lambda t, v: f"<div class='kpi'><span class='mut'>{t}</span><b>{v}</b></div>"
    kpis = (kp("GPU util", f"{g[0]} %") + kp("VRAM", f"{int(g[1] or 0) / 1024:.0f} / {int(g[2] or 0) / 1024:.0f} GB") + kp("GPU temp", f"{g[3]} °C") + kp("power", f"{g[4]} W")
            + kp("keep-alive", f"<span class='{'ok' if ok else 'bad'}'>{'alive' if ok else 'STALE'} ({age}s)</span>"))
    steps = _plan()
    plan = "".join(f"<li>{a} {b}</li>" for a, b in steps)
    return (f"{CSS}<div class='d'><div class='card'><h2 style='margin-top:0'>▶ Right now — <span class='tag'>{html.escape(_rd('/work/logs/current.name', 'idle'))}</span> <span class='mut' style='font-size:12px'>{time.strftime('%H:%M:%S UTC', time.gmtime())}</span></h2>"
            f"{prog}{best}<div class='grid'>{kpis}</div><pre class='mut' style='font-size:11px;margin:8px 0 0'>{html.escape(jobs)}</pre></div>"
            f"<div class='card'><b>Pipeline</b> <span class='mut'>(updated by the chain script)</span><ul style='margin:6px 0 0;padding-left:18px;line-height:1.7'>{plan}</ul></div></div>")


def score_card():
    d = cg._j(SCORE, {})
    sets = ["test_slr54", "test_fleurs", "test_cv17", "test_iv"]
    names = {"test_slr54": "OpenSLR-54", "test_fleurs": "FLEURS", "test_cv17": "Common Voice 17", "test_iv": "IndicVoices (conversational)"}
    rows = d.get("rows", [])
    best = {sp: min([r["res"][sp][0] for r in rows if sp in r["res"]], default=None) for sp in sets}
    body = ""
    for r in rows:
        cells = ""
        for sp in sets:
            v = r["res"].get(sp)
            cells += "<td>" + (f"<b>{v[0]:.1f}</b> <span class='mut'>/ {v[1]:.1f}</span>" if v else "<span class='mut'>—</span>") + "</td>" if not (v and v[0] == best[sp]) else f"<td class='ok'>🏆 {v[0]:.1f} <span class='mut'>/ {v[1]:.1f}</span></td>"
        body += f"<tr class='{'me' if r.get('mine') else ''}'><td>{html.escape(r['name'])}<br><span class='mut' style='font-size:12px'>{html.escape(r.get('note', ''))}</span></td><td>{html.escape(r.get('size', ''))}</td>{cells}</tr>"
    head = "".join(f"<th>{names[s]}<br>WER / CER %</th>" for s in sets)
    return (f"{CSS}<div class='d'><div class='card'><h2 style='margin-top:0'>🏁 Scoreboard — frozen, speaker- &amp; sentence-disjoint test sets</h2>"
            f"<table><tr><th>system</th><th>size</th>{head}</tr>{body}</table>"
            f"<p class='mut'>{html.escape(d.get('footnote', 'Same text normaliser and metric for every system. Lower is better. 🏆 = best in column.'))}</p></div></div>")


def curves_card():
    tr, ev = parse_log()
    loss = {"train loss": [(s, l) for s, l, _, _ in tr][::3]}
    wer = {k.replace("dev_", ""): [(s, d[k]["wer"]) for s, d in ev if k in d] for k in ("dev_slr54", "dev_fleurs", "dev_iv")}
    cer = {k.replace("dev_", ""): [(s, d[k]["cer"]) for s, d in ev if k in d] for k in ("dev_slr54", "dev_fleurs", "dev_iv")}
    return (f"{CSS}<div class='d'><div class='card'><h2 style='margin-top:0'>📉 Live curves — current run</h2>"
            + cg.svg(loss, "CTC loss", w=360, h=170, logy=True) + cg.svg(wer, "dev WER % (every 1000 steps)", w=360, h=170) + cg.svg(cer, "dev CER %", w=360, h=170) + "</div></div>")


def samples_pool():
    s = cg._j(SAMPLES, [])
    return s if isinstance(s, list) else []


SPLITS = ["all", "test_fleurs", "test_slr54", "test_cv17", "test_iv"]
PER = 5


def samples_pages():
    return max(1, -(-len(samples_pool()) // PER))


def samples_card(split="all", page=1):
    allr = samples_pool()
    if not allr:
        return f"{CSS}<div class='d'><div class='card'><h2>🎧 Unseen test clips</h2><span class='mut'>generated after training finishes (scripts/make_samples_pro.py)</span></div></div>"
    s = [x for x in allr if split in ("all", None) or x["split"] == split]
    npg = max(1, -(-len(s) // PER)); page = min(max(1, int(page)), npg)
    names = list((allr[0].get("baselines") or {}).keys())
    agg = lambda f: (sum(cg._wer(x["ref"], f(x)) for x in s) / len(s)) if s else 0.0
    summ = f"mean per-clip WER over {len(s)} clips — <b>Shrota {agg(lambda x: x['deva']):.1f}%</b>" + "".join(f" · {html.escape(n)} {agg(lambda x, n=n: x['baselines'].get(n, '')):.1f}%" for n in names)
    rows = ""
    for x in s[(page - 1) * PER: page * PER]:
        bl = x.get("baselines") or {}
        rows += (f"<tr><td><span class='tag'>{html.escape(x['split'].replace('test_', ''))}</span><br><audio controls preload='none' src='data:audio/wav;base64,{x['wav_b64']}' style='width:200px'></audio></td>"
                 f"<td>{html.escape(x['ref'])}</td><td>{cg._wcell(x['ref'], x['deva'])}</td>"
                 f"<td>{html.escape(x['roman'])}<br><span class='mut'>casual: {html.escape(x.get('roman_casual', ''))}</span></td>"
                 + "".join(f"<td>{cg._wcell(x['ref'], bl.get(n, '')[:240])}</td>" for n in names) + "</tr>")
    hdr = "".join(f"<th>{html.escape(n)}</th>" for n in names)
    return (f"{CSS}<div class='d'><div class='card'><h2 style='margin-top:0'>🎧 Unseen test audio — Ground truth | Shrota Devanagari | Shrota Romanized | Baselines</h2>"
            f"<p class='mut'>{summ} · page {page}/{npg}</p><table><tr><th>clip</th><th>Ground truth</th><th>Shrota (Devanagari)</th><th>Shrota (Romanized)</th>{hdr}</tr>{rows}</table></div></div>")


def autopilot_card():
    """What the unattended pipeline is doing / has done: stage ticks, data prep, HF checkpoint sync, last ship, supervisor events."""
    st = sorted(glob.glob("/work/stages/*.done"), key=os.path.getmtime)
    fails = {os.path.basename(p)[:-6]: _rd(p) for p in glob.glob("/work/stages/*.fails")}
    ticks = "".join(f"<span class='tag' style='background:#dafbe1;color:#1a7f37;margin:2px'>✔ {os.path.basename(p)[:-5]}</span>" for p in st)
    ticks += "".join(f"<span class='tag' style='background:#ffebe9;color:#cf222e;margin:2px'>✗ {k} ×{v}</span>" for k, v in fails.items()
                     if not os.path.exists(f"/work/stages/{k}.done"))
    # data: IndicVoices v3
    v3 = os.path.getsize("/work/data/iv_official/v3_Nepali_train.tgz") if os.path.exists("/work/data/iv_official/v3_Nepali_train.tgz") else \
        sum(os.path.getsize(p) for p in glob.glob("/work/data/iv_official/v3_Nepali_train.tgz.p*") if not p.endswith(".pre")) + \
        (os.path.getsize("/work/data/iv_official/v3_Nepali_train.tgz.pre") if os.path.exists("/work/data/iv_official/v3_Nepali_train.tgz.pre") else 0)
    a3 = cg._j("/work/shrota3/cache_iv3/iv3_audit.json", None)
    if os.path.exists("/work/shrota3/cache_iv3/READY") and a3:
        data = f"<span class='ok'>ready</span> · train total <b>{a3['train_hours_total']} h</b> (+{a3['train_hours_v3']} h from v3) · leak checks {sum(a3['leak_checks'].values())} ✔"
    else:
        data = f"v3 archive {100 * v3 / 36141569930:.0f}% downloaded{' · preparing shards' if v3 >= 36141569930 else ''}"
    ship = cg._j("/work/release/shipped.json", None)
    shp = (f"<span class='ok'>shipped</span> mean WER <b>{ship['metric']:.2f}</b> ← {html.escape(os.path.basename(str(ship['candidate'])))}" if ship else "nothing shipped yet (gate: must beat previous Fast browser model)")
    sync = _sh("grep -h 'uploaded' /work/logs/supervisor_children.log | tail -3")
    ev = _sh("tail -12 /work/logs/chain.out")
    sup = _sh("tail -4 /work/logs/supervisor.log")
    hb = [int(x) for x in (_rd("/work/heartbeat"), _rd("/work/heartbeat2")) if x.isdigit()]
    age = int(time.time() - max(hb)) if hb else -1
    dl = _rd("/work/stages/deadline"); left = (int(dl) - time.time()) / 3600 if dl.isdigit() else 0
    return (f"{CSS}<div class='d'><div class='card'><h2 style='margin-top:0'>🤖 Autopilot <span class='mut' style='font-size:12px'>self-healing: supervisor restarts anything that dies; training resumes from the last checkpoint</span></h2>"
            f"<p>{ticks or '<span class=mut>no stage finished yet</span>'}</p>"
            f"<table><tr><td>Training data</td><td>{data}</td></tr><tr><td>Public site</td><td>{shp}</td></tr>"
            f"<tr><td>Keep-alive</td><td><span class='{'ok' if 0 <= age < 180 else 'bad'}'>last beat {age}s ago</span> · new long rounds stop in {max(left, 0):.1f} h</td></tr>"
            f"<tr><td>Checkpoint backup</td><td><pre class='mut' style='font-size:11px;margin:0'>{html.escape(sync) or 'first upload pending'} → huggingface.co/NikitHamal/shrota-pro-ckpt</pre></td></tr></table>"
            f"<details><summary class='mut'>pipeline events</summary><pre style='font-size:11px'>{html.escape(ev)}\n{html.escape(sup)}</pre></details></div></div>")
