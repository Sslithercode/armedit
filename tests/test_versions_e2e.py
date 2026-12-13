"""End to end on a scratch workspace with the shipped example group (release_height): two stacked edits accepted as
layers, the first disabled (the second becomes unverified), verify, checkout of the first version, merge, and the
merged file compared with the effective policy. Light on purpose: small bias/scale ops, every rollout on the screen
seeds, 2 random edits, 2 workers.

    uv run python -m pytest tests/test_versions_e2e.py -q
"""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from armedit import edit
from armedit.policy import load_torch

HERE = Path(__file__).parent
SORT_RUN = HERE / "fixtures" / "so100_sort_run"
TASK = "so100/sort"
GROUP = "release_height"

# edit A: small bias/scale ops only (it doesn't reach the goal: accepted with --force-reason, so it stays unverified)
NUDGE = [{"op": "bias", "layer": "L2", "unit": 3, "delta": 0.01}, {"op": "scale_unit", "layer": "L2", "unit": 9,
                                                                    "scale": 0.97}]
# edit B: the example's shift (lower_release) plus a small bias op
SMALL = {"op": "bias", "layer": "L2", "unit": 5, "delta": 0.01}


@pytest.fixture
def ws(tmp_path, monkeypatch):
    from armedit import rollouts as R
    from armedit import workflow as W
    from armedit.workspace import init_workspace
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    screen = lambda ctx, name: list(ctx["task"].seeds["screen" if name == "val_rollouts" else name])
    monkeypatch.setattr(W, "seeds", screen)
    from armedit.ops import inspect as I
    monkeypatch.setattr(I, "seeds", screen)
    init = R.Runner.__init__
    monkeypatch.setattr(R.Runner, "__init__",
                        lambda self, task, run_dir, workers=None, behaviors=None: init(self, task, run_dir, 2, behaviors))
    w = init_workspace(tmp_path / "ws")
    shutil.copytree(SORT_RUN / "bank", w.run_dir(TASK) / "bank")      # the state bank (setup --no-bank skips it)
    return w


def _edit(gdir, name, ops):
    """edits/<name>/ with lower_release's request and a plan of `ops`."""
    src = gdir / "edits" / "lower_release"
    d = gdir / "edits" / name
    d.mkdir(parents=True)
    shutil.copy(src / "request.yaml", d / "request.yaml")
    plan = yaml.safe_load((src / "plan.yaml").read_text(encoding="utf8"))
    plan["ops"] = ops
    if not any(o["op"] == "shift" for o in ops):
        plan["cards"], plan["prediction"] = [], {}
    (d / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf8")


def test_two_stacked_edits_disable_verify_checkout_merge(ws, tmp_path):
    from armedit import versions as V
    from armedit.ops import OpRefused, run_op
    run = ws.run_dir(TASK)
    gdir = run / "groups" / GROUP
    from armedit.task import Task
    pol0 = Task(TASK).load_policy()                                   # the base (the task's default policy)
    op = lambda command, **kw: run_op(command, TASK, ws, **kw)
    op("setup", no_bank=True)
    shift = yaml.safe_load((gdir / "edits" / "lower_release" / "plan.yaml").read_text(encoding="utf8"))["ops"]
    _edit(gdir, "nudge", NUDGE)
    _edit(gdir, "lower_nudged", shift + [SMALL])

    # two stacked edits, each checked on the version below it and accepted as a layer
    op("edit-check", group=GROUP, name="nudge", random=2, save=True)
    a = op("edit-accept", group=GROUP, name="nudge", force_reason="e2e: a small stacked edit")["accepted"]
    chk = op("edit-check", group=GROUP, name="lower_nudged", random=2, save=True)
    assert chk["passed"], chk["failed"]
    b = op("edit-accept", group=GROUP, name="lower_nudged")["accepted"]
    st = V.Stack.load(run)
    base = st.base
    v1, v2 = V.version_id(base, [a]), V.version_id(base, [a, b])
    assert [x["id"] for x in st.layers] == [a, b] and st.active == v2
    h = op("history")
    assert [x["name"] for x in h["layers"]] == ["nudge", "lower_nudged"] and h["layers"][0]["forced"]
    # A was accepted over a failed check: never verified; B was checked on A
    assert h["layers"][0]["unverified"] is True and h["layers"][0]["verified_on"] is None
    assert h["layers"][1]["unverified"] is False and h["layers"][1]["verified_on"] == v1

    # disable the first: the second is now unverified, and merge refuses
    out = op("disable", edit=a)
    assert out["unverified"] == [b] and out["version"] == V.version_id(base, [b])
    with pytest.raises(OpRefused, match="unverified"):
        op("merge", out=str(tmp_path / "refused.pt"))
    assert not (tmp_path / "refused.pt").exists()

    # verify re-checks it on the new stack; then merge goes through
    ver = op("verify", edit=b, random=2)
    assert ver["passed"] is True and ver["ops_match"] is True and ver["checked_on"] == V.version_id(base, [])
    assert op("history")["layers"][1]["unverified"] is False
    m = op("merge", out=str(tmp_path / "head.pt"))
    eff, version, _ = V.effective_policy(run, pol0, V.Stack.load(run))
    assert m["version"] == version and edit.identical(load_torch(m["out"]), eff)

    # re-enable the first (the second is unverified again) and check out the first version: it holds only the
    # forced first layer, which is still unverified, so merge needs --force-reason
    op("enable", edit=a)
    assert V.Stack.load(run).layers[1].get("unverified") is True
    assert op("checkout", version=v1)["version"] == v1
    with pytest.raises(OpRefused, match="unverified"):
        op("merge", out=str(tmp_path / "first.pt"))
    m = op("merge", out=str(tmp_path / "first.pt"), force_reason="e2e: deploy the nudge alone")
    assert m["forced_layers"] == [{"id": a, "forced": "e2e: a small stacked edit"}] and m["unverified"] == [a]
    st = V.Stack.load(run)
    eff, version, _ = V.effective_policy(run, pol0, st)
    merged = load_torch(m["out"])
    assert version == v1 and m["layers"] == [a] and edit.identical(merged, eff)
    assert edit.identical(merged, edit.apply(pol0, V.read_layer(run, a)["ops"])[0])
    man = json.loads(Path(m["manifest"]).read_text())
    assert man["version"] == v1 and [x["id"] for x in man["layers"]] == [a] and man["base"] == base
    assert man["layers"][0]["forced"] == "e2e: a small stacked edit" and man["forced"] == "e2e: deploy the nudge alone"
    assert op("history")["checked_out"] is True
