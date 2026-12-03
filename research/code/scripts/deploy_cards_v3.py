#!/usr/bin/env python3
"""Add/refresh the Shrota-v3 live cards in the running MoLab marimo session.

Only our own cells (ids S3hd/S3au/S3ex/S3gp) are created/updated; no other cell is deleted, nothing is persisted over
the notebook file, no process is signalled.   python3 scripts/deploy_cards_v3.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import molab_exec as mx  # noqa: E402

LOAD = ('import sys as _sys, importlib.util as _iu, marimo as _mo\n'
        '_s = _iu.spec_from_file_location("cards_v3", "/work/shrota3/repo/monitor/cards_v3.py"); s3 = _iu.module_from_spec(_s); _sys.modules["cards_v3"] = s3; _s.loader.exec_module(s3)\n'
        's3_refresh = _mo.ui.refresh(default_interval="10s", label="live (10 s)")\n'
        '_mo.vstack([s3_refresh, _mo.Html(s3.header())])\n')
CELLS = {
    "S3hd": LOAD,
    "S3au": "import marimo as _mo\ns3_refresh.value\n_mo.Html(s3.card_audit())\n",
    "S3ex": "import marimo as _mo\ns3_refresh.value\n_mo.Html(s3.card_experiments())\n",
    "S3gp": "import marimo as _mo\ns3_refresh.value\n_mo.Html(s3.card_gpu_ready())\n",
}

if __name__ == "__main__":
    c = mx.get_client()
    r = c.api_post("/api/kernel/run", {"cellIds": list(CELLS), "codes": list(CELLS.values())})
    print("ran", list(CELLS), str(r)[:200])
