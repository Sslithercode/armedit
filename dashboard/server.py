"""Local dashboard server: JSON API over content/sim/verify, plus the static page.

Writes only under dashboard/saved/ (paths.SAVED). Heavy work runs off the event loop: single episodes through
run_in_threadpool, batches and verifications in background threads tracked in an in-memory job table.
"""
import copy
import re
import shutil
import sys
import threading
import uuid
from datetime import datetime
from typing import Optional

if __package__ in (None, ""):   # `python dashboard/server.py`
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from dashboard.agent import checklist, runner
from dashboard import agent_api, content, paths, sim, verify as verify_mod
from dashboard import real as real_mod
from armedit import edit as edit_mod, policy as policy_mod, workflow  # noqa: E402

NAME = r"^[a-z0-9_-]{1,40}$"
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])$")   # Windows device names cannot be folders
_SCALE_OPS = ("scale_out", "scale_unit", "scale")
_UNIT = re.compile(r"(L\d+)\.(n\d+(?:\+n\d+)*)")

@asynccontextmanager
async def _lifespan(_app):
    runner.recover()   # launched agent runs: reattach live processes, mark dead ones interrupted
    yield


app = FastAPI(title="Edited-policy dashboard", lifespan=_lifespan)
app.include_router(agent_api.router)


@app.middleware("http")
async def _no_stale_page(request, call_next):
    """The page and its scripts are revalidated on every load, so a restarted server's new page is never hidden
    behind the browser's cached copy (they are small and local)."""
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
STATIC = paths.ROOT / "dashboard" / "static"
STATIC.mkdir(exist_ok=True)   # empty until Task 6 adds the page
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_JOBS, _VERIFY_RUNNING = {}, {}
_LOCK = threading.Lock()
_EDITS = {}


class EditRef(BaseModel):
    task: str
    group: Optional[str] = None
    edit: Optional[str] = None
    values: dict[str, float] = Field(default_factory=dict)


class RunBody(EditRef):
    seed: int
    request_id: int = 0
    undo: bool = False


class SaveBody(EditRef):
    name: str = Field(pattern=NAME)


class VerifyBody(BaseModel):
    name: str = Field(pattern=NAME)


# ---------------------------------------------------------------- helpers

def _task_or_404(task):
    if task not in paths.TASKS:
        raise HTTPException(404, f"unknown task {task!r}")


def _edit(task, group, edit):
    """load_edit result, or None for a task without an edit (transport: the original policy only)."""
    _task_or_404(task)
    if not group or not edit:
        return None
    key = (task, group, edit)
    if key not in _EDITS:
        if not (paths.TASKS[task]["run"] / "groups" / group / "edits" / edit).is_dir():
            raise HTTPException(404, "unknown edit")
        _EDITS[key] = content.load_edit(task, group, edit)
    return _EDITS[key]


def _set_value(op, v):
    key = next((k for k in (("scale",) if op["op"] in _SCALE_OPS else ("delta",) if op["op"] == "bias" else ("amount",))), None)
    if op["op"] == "add_unit" and "scale" in op and "amount" not in op:
        key = "scale"
    op[key] = float(v)


def _card_ops(e, group, task, cid, v):
    """Ops that apply a slider value to a card that is not an edit handle."""
    card = next((c for c in e["cards"] if c["id"] == cid), None)
    if card is None or card["is_edit_handle"]:
        raise HTTPException(422, f"no adjustable card {cid!r}")
    if card["kind"] == "direction":
        raw = sim._card_yaml(task, group, cid)
        f = sim._direction_file(raw) if raw else None
        if f is None:
            raise HTTPException(422, f"card {cid!r} has no direction file")
        op = {"op": "shift", "layer": raw.get("direction_layer", "input"), "card": cid,
              "vector": {"file": str(f)}, "amount": float(v)}
        sens = raw.get("sensitivity") or {}
        for k in ("gate", "gate_norm"):   # applied the way its dose curve was measured
            if sens.get(k) is not None:
                op[k] = sens[k]
        return [op]
    if card["kind"] == "input":
        return [{"op": "flip_input", "input": cid[2:], "amount": float(v), "card": cid}]
    m = _UNIT.fullmatch(cid)
    if card["kind"] not in ("unit", "set") or not m:
        raise HTTPException(422, f"card {cid!r} cannot be adjusted")
    return [{"op": "scale_unit", "layer": m.group(1), "unit": int(u[1:]), "scale": float(v), "card": cid}
            for u in m.group(2).split("+")]


def build_ops(task, group, edit, values):
    """(ops with the slider values applied, how many values form an unmeasured combination).

    Measured: the original network (every value at its identity), the saved edit (every value at its saved
    value), and any single change from the original (the dose curves). Anything else counts its changes
    from the original; more than one is an unmeasured combination."""
    e = _edit(task, group, edit)
    if e is None:
        return [], 0
    ops, extra, changed = copy.deepcopy(e["ops"]), [], 0
    at_saved = len(values) >= len(ops)
    for k, v in values.items():
        kind, _, ref = k.partition(":")
        if kind == "op" and ref.isdigit() and int(ref) < len(ops):
            i = int(ref)
            identity = 1.0 if content._op_name(ops[i]) == "scale" else 0.0
            if abs(float(v) - identity) > 1e-12:
                changed += 1
            if abs(float(v) - e["saved_values"][i]) > 1e-12:
                at_saved = False
            _set_value(ops[i], v)
        elif kind == "card" and ref:
            card = next((c for c in e["cards"] if c["id"] == ref), None)
            identity = 1.0 if card and card["slider"]["op"] == "scale" else 0.0
            if abs(float(v) - identity) > 1e-12:
                changed += 1
                at_saved = False
            extra += _card_ops(e, group, task, ref, v)
        else:
            raise HTTPException(422, f"bad value key {k!r}")
    return ops + extra, (0 if at_saved else changed)


def _job(fn):
    jid = uuid.uuid4().hex[:12]
    _JOBS[jid] = {"state": "running", "result": None, "error": None}

    def work():
        try:
            res = fn()
            _JOBS[jid].update(state="done", result=res)
        except BaseException as e:  # noqa: BLE001 - a worker failure becomes an "error" job, never a hung one
            _JOBS[jid].update(state="error", error=f"{type(e).__name__}: {e}")
    threading.Thread(target=work, daemon=True).start()
    return jid


def _saved_dir(name):
    d = paths.SAVED / name
    if not d.is_dir():
        raise HTTPException(404, f"no saved edit {name!r}")
    return d


# ---------------------------------------------------------------- read endpoints

@app.get("/api/tasks")
def api_tasks():
    paths.refresh_tasks()
    return content.list_tasks()


@app.get("/api/scene/{task}")
async def api_scene(task: str):
    _task_or_404(task)
    return await run_in_threadpool(sim.scene, task)


@app.get("/api/history/{task}/{group}")
def api_history(task: str, group: str):
    paths.refresh_tasks()
    _task_or_404(task)
    run = paths.TASKS[task]["run"]
    if not re.fullmatch(NAME, group) or not (run / "groups" / group).is_dir():
        raise HTTPException(404, f"unknown group {group!r}")
    return checklist.build(run, group)


@app.get("/api/edit/{task}/{group}/{edit}")
async def api_edit(task: str, group: str, edit: str):
    e = await run_in_threadpool(_edit, task, group, edit)
    return {**e, "seeds": sim.val_seeds(task)[:20]}


# ---------------------------------------------------------------- run / batch

def _run(b: RunBody):
    e = _edit(b.task, b.group, b.edit)
    cards = e["cards"] if e else []
    out = {"request_id": b.request_id,
           "original": sim.run_episode(b.task, b.seed, [], cards, b.group),
           "edited": None, "unmeasured_combination": False, "weights_identical": None}
    if e is None:
        return out
    ops, changed = build_ops(b.task, b.group, b.edit, b.values)
    out["unmeasured_combination"] = changed > 1
    if b.undo:
        base = sim.build_policy(b.task, [])
        edited, log = edit_mod.apply(base, workflow.resolve_ops(sim._task(b.task), ops, paths.TASKS[b.task]["run"]))
        out["weights_identical"] = bool(edit_mod.identical(edit_mod.undo(edited, log), base))
        ops = []
    out["edited"] = sim.run_episode(b.task, b.seed, ops, cards, b.group)
    return out


@app.post("/api/run")
async def api_run(b: RunBody):
    return await run_in_threadpool(_run, b)


@app.post("/api/batch")
async def api_batch(b: EditRef):
    ops, _ = await run_in_threadpool(build_ops, b.task, b.group, b.edit, b.values)
    return {"job": _job(lambda: sim.batch_mean(b.task, sim.val_seeds(b.task), ops))}


@app.get("/api/job/{job}")
def api_job(job: str):
    j = _JOBS.get(job)
    if j is None:
        raise HTTPException(404, "unknown job")
    return {"state": j["state"], "result": j["result"], "error": j["error"]}


# ---------------------------------------------------------------- save / verify

def _save(b: SaveBody):
    if _RESERVED.match(b.name):
        raise HTTPException(422, "reserved name")
    if not b.group or not b.edit:
        raise HTTPException(422, "nothing to save: this task has no edit")
    ops, _ = build_ops(b.task, b.group, b.edit, b.values)
    pol = sim.build_policy(b.task, ops)
    root = paths.SAVED.resolve()
    d = (root / b.name)
    if d.resolve().parent != root:
        raise HTTPException(422, "bad name")
    root.mkdir(parents=True, exist_ok=True)
    try:
        d.mkdir()
    except FileExistsError:
        raise HTTPException(409, f"a saved edit named {b.name!r} already exists")
    try:
        policy_mod.save_torch(pol, d / "policy.pt")
        rec = {"task": b.task, "group": b.group, "source_edit": b.edit, "ops": ops, "values": dict(b.values),
               "created": datetime.now().isoformat(timespec="seconds"), "status": "unverified"}
        (d / "record.yaml").write_text(yaml.safe_dump(rec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    except BaseException:   # never leave a half-written saved edit behind
        shutil.rmtree(d, ignore_errors=True)
        raise
    return {"path": str(d), "status": "unverified"}


@app.post("/api/save")
async def api_save(b: SaveBody):
    return await run_in_threadpool(_save, b)


@app.post("/api/verify")
def api_verify(b: VerifyBody):
    d = _saved_dir(b.name)
    with _LOCK:   # one verification per saved name at a time: a second request gets the running job
        running = _VERIFY_RUNNING.get(b.name)
        if running and _JOBS[running]["state"] == "running":
            return {"job": running}

        def go():
            try:
                res = verify_mod.verify(d)
            finally:
                with _LOCK:
                    _VERIFY_RUNNING.pop(b.name, None)
            if res.get("status") in ("verified", "failed"):
                p = d / "record.yaml"
                rec = yaml.safe_load(p.read_text(encoding="utf-8"))
                rec["status"] = res["status"]
                p.write_text(yaml.safe_dump(rec, sort_keys=False, allow_unicode=True), encoding="utf-8")
            return res
        _VERIFY_RUNNING[b.name] = jid = _job(go)
    return {"job": jid}


# ---------------------------------------------------------------- the physical arm (Real tab, sorting only)

class RealRunBody(EditRef):
    color: str = "orange"
    slow: float = 3.0
    pause_before_release: bool = False


def _real_call(fn, *a):
    try:
        return fn(*a)
    except real_mod.Busy as e:
        raise HTTPException(409, str(e))
    except real_mod.Unavailable as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/api/real/status")
def api_real_status():
    return real_mod.CONTROLLER.status()


@app.post("/api/real/home")
def api_real_home():
    return _real_call(real_mod.CONTROLLER.home)


@app.post("/api/real/open")
def api_real_open():
    return _real_call(real_mod.CONTROLLER.open_gripper)


@app.post("/api/real/stop")
def api_real_stop():
    return real_mod.CONTROLLER.stop()


def _real_run(b: RealRunBody):
    _task_or_404(b.task)
    if paths.TASKS[b.task].get("env") != "so100_sort":
        raise HTTPException(422, "the real arm is set up for the sorting task only")
    ops, changed = build_ops(b.task, b.group, b.edit, b.values)
    policy = sim.build_policy(b.task, ops)
    summary = {"task": b.task, "group": b.group, "edit": b.edit, "values": dict(b.values),
               "unmeasured_combination": changed > 1, "ops": len(ops)}
    return _real_call(real_mod.CONTROLLER.run, b.task, policy, summary, b.color, float(b.slow),
                      bool(b.pause_before_release))


@app.post("/api/real/run")
async def api_real_run(b: RealRunBody):
    return await run_in_threadpool(_real_run, b)


@app.get("/api/real/camera.jpg")
def api_real_camera():
    from fastapi.responses import Response
    jpg = real_mod.CONTROLLER.camera_jpeg()
    if jpg is None:
        raise HTTPException(404, "no camera still yet")
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- page

@app.get("/")
def index():
    page = STATIC / "index.html"
    if page.exists():
        return FileResponse(page)
    return PlainTextResponse("dashboard/static/index.html is not built yet.", status_code=404)


def main(port=8765):
    import threading as th
    import webbrowser
    import uvicorn
    th.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}/")).start()
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
