#!/usr/bin/env python3
"""Create/refresh the live GPU-sprint cards in the running MoLab marimo notebook via marimo._code_mode
(no UI clicks; only cells tagged '# GPUCARD:<id>' are created/edited; nothing else is deleted).

    MARIMO_TOKEN=... python3 scripts/deploy_cards_gpu.py <molab_url>        # run locally, executes remotely
"""
import json, os, subprocess, sys

URL = sys.argv[1] if len(sys.argv) > 1 else open("/tmp/molab_url").read().strip()
CELLS = {
    "hd": ('# GPUCARD:hd\nimport importlib.util as _iu, sys as _sys, marimo as _mo\n'
           '_s = _iu.spec_from_file_location("cards_gpu", "/work/Shrota/monitor/cards_gpu.py"); gc = _iu.module_from_spec(_s); _sys.modules["cards_gpu"] = gc; _s.loader.exec_module(gc)\n'
           'gc_refresh = _mo.ui.refresh(default_interval="10s", label="live (10 s)")\n_mo.vstack([gc_refresh, _mo.Html(gc.header())])\n'),
    "sh": "# GPUCARD:sh\nimport marimo as _mo\ngc_refresh.value\n_mo.Html(gc.card_shrota())\n",
    "ab": "# GPUCARD:ab\nimport marimo as _mo\ngc_refresh.value\n_mo.Html(gc.card_ablation())\n",
    "tl": "# GPUCARD:tl\nimport marimo as _mo\ngc_refresh.value\n_mo.Html(gc.card_tlm())\n",
    "bl": "# GPUCARD:bl\nimport marimo as _mo\ngc_refresh.value\n_mo.Html(gc.card_baselines())\n",
    "lm": "# GPUCARD:lm\nimport marimo as _mo\ngc_refresh.value\n_mo.Html(gc.card_lm())\n",
    "smc": ("# GPUCARD:smc\nimport marimo as _mo\n"
            "sm_split = _mo.ui.dropdown(gc.SAMPLE_SPLITS, value='all', label='split')\n"
            "sm_page = _mo.ui.slider(1, max(1, gc.samples_meta()['pages']), value=1, label='page', show_value=True)\n"
            "sm_reload = _mo.ui.button(label='reload samples.json')\n"
            "_mo.hstack([sm_split, sm_page, sm_reload], justify='start')\n"),
    "sm": "# GPUCARD:sm\nimport marimo as _mo\nsm_reload.value\n_mo.Html(gc.card_samples(sm_split.value, sm_page.value))\n",
    "sc": "# GPUCARD:sc\nimport marimo as _mo\ngc_refresh.value\n_mo.Html(gc.card_scorecard())\n",
}
REMOTE = f'''
import marimo._code_mode as cm
CELLS = {json.dumps(CELLS)}
async with cm.get_context() as ctx:
    have = {{}}
    for c in ctx.cells.values():
        first = (c.code or "").split("\\n", 1)[0]
        if first.startswith("# GPUCARD:"):
            have[first[10:]] = c.id
    prev = None; ids = {{}}
    for k, code in CELLS.items():
        if k in have:
            ctx.edit_cell(have[k], code); prev = have[k]
        else:
            prev = ctx.create_cell(code, after=prev) if prev else ctx.create_cell(code)
        ids[k] = prev
    for k in CELLS:
        ctx.run_cell(ids[k])
    print("cells:", list(CELLS), "existing:", list(have))
'''
env = dict(os.environ, MARIMO_TOKEN=open("/tmp/molab_token").read().strip())
open("/tmp/_deploy_cards.py", "w").write(REMOTE)
r = subprocess.run([sys.executable, "-m", "marimo", "pair", "execute", "--url", URL, "--token-file", "/tmp/molab_token"] + (["--session", open("/tmp/molab_session").read().strip()] if os.path.exists("/tmp/molab_session") else []) + ["--code-file", "/tmp/_deploy_cards.py"], capture_output=True, text=True, env=env)
print(r.stdout[-1500:], r.stderr[-500:])
