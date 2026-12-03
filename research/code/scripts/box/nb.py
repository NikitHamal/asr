import marimo._code_mode as cm
async with cm.get_context() as ctx:
    for c in list(ctx.cells.values()):
        if c.id != "setup":
            ctx.delete_cell(c.id)
    SETUP = '''import sys, importlib, threading, time, os, marimo as mo
sys.path.insert(0, "/work/Shrota/monitor")
import cards_gpu, dash
importlib.reload(cards_gpu); importlib.reload(dash)
def _beat():
    while True:
        try: open("/work/heartbeat", "w").write(str(int(time.time())))
        except Exception: pass
        time.sleep(20)
if not getattr(sys.modules["builtins"], "_shrota_beat", False):
    setattr(sys.modules["builtins"], "_shrota_beat", True)
    threading.Thread(target=_beat, daemon=True).start()
refresh = mo.ui.refresh(default_interval="10s", label="🔴 live (10 s)")
mo.vstack([mo.md("# Shrota · mission control"), refresh])'''
    ctx.edit_cell("setup", code=SETUP)
    a = "setup"
    b = ctx.create_cell('refresh.value\nmo.Html(dash.now_card())', after=a, name="now")
    b2 = ctx.create_cell('refresh.value\nmo.Html(dash.autopilot_card())', after=b, name="autopilot")
    c = ctx.create_cell('refresh.value\nmo.Html(dash.score_card())', after=b2, name="scoreboard")
    d = ctx.create_cell('refresh.value\nmo.Html(dash.curves_card())', after=c, name="curves")
    e = ctx.create_cell('''sm_split = mo.ui.dropdown(dash.SPLITS, value="all", label="test set")
sm_page = mo.ui.slider(1, dash.samples_pages(), value=1, label="page", show_value=True)
mo.hstack([sm_split, sm_page], justify="start")''', after=d, name="sample_controls")
    f = ctx.create_cell('mo.Html(dash.samples_card(sm_split.value, sm_page.value))', after=e, name="samples")
    for x in (a, b, b2, c, d, e, f):
        ctx.run_cell(x)
print("notebook rebuilt")
