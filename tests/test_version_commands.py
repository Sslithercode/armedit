"""Version commands (armedit.ops.versions): history, show, diff, enable/disable, revert, checkout, verify, merge;
the unverified rule; edit-undo --group; refusals as SystemExit.

    uv run python -m pytest tests/test_version_commands.py -q
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from armedit import edit
from armedit.policy import load_torch

HERE = Path(__file__).parent
SORT_RUN = HERE / "fixtures" / "so100_sort_run"
TASK = "so100/sort"


@pytest.fixture
def sort_run(monkeypatch, tmp_path):
    """(task, base policy, run dir, root): the sorting task's fixture run in a scratch workspace-like folder."""
    from armedit.task import Task
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    root = tmp_path / "ws"
    run = root / "runs" / "so100" / "sort"
    shutil.copytree(SORT_RUN, run)
    monkeypatch.chdir(root)
    task = Task(TASK)
    return task, task.load_policy(), run, root


def op(command, /, **kw):
    from armedit.ops import run_op
    return run_op(command, TASK, None, run="runs/so100/sort", **kw)


def _direction(root, rel, layer, n, seed):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"layer": layer, "vector": (np.random.default_rng(seed).standard_normal(n) * 0.05).tolist()}))
    return p


OPS1 = [{"op": "bias", "layer": "L1", "unit": 11, "delta": -0.2}]
OPS2 = [{"op": "scale_unit", "layer": "L2", "unit": 9, "scale": 0.7}, {"op": "bias", "layer": "L2", "unit": 4, "delta": 0.1}]


def _stack(run, pol, *opss, names=None):
    """A stack with one layer per ops list (group g); returns (stack, [versions v0..vn], [layers])."""
    from armedit import versions as V
    st = V.Stack.load(run, pol)
    vs, ls = [st.active], []
    for i, ops in enumerate(opss):
        ls.append(st.append(V.make_layer(st.active, ops, group="g", name=(names or [f"l{i}" for i in range(9)])[i],
                                         request={"change": [{"member": "m", "direction": "decrease"}]},
                                         verdict={"passed": True, "failed": [], "weak_checks": []})))
        vs.append(st.active)
    st.save()
    return st, vs, ls


def _load(run):
    from armedit import versions as V
    return V.Stack.load(run)


def _chain(task, pol, root, run):
    """A adds U.lift; B shifts gated by U.lift and adds U.two; C shifts gated by U.two (B needs A, C needs B)."""
    from armedit import versions as V
    _direction(root, "dirs/d_L1.json", "L1", 256, 3)
    unit = lambda name, amount=0.0: {"op": "add_unit", "layer": "L1", "name": name, "detector": {
        "terms": {"grip_z": 3.0}, "bias": -0.1, "shape": "ramp"}, "action": {"shift": {"vector": {"file": "dirs/d_L1.json"}}},
        "amount": amount}
    ops_a = V.resolve_layer_ops(pol, [unit("lift")], task, root, run=run)
    pa = edit.apply(pol, ops_a)[0]
    ops_b = V.resolve_layer_ops(pa, [{"op": "shift", "layer": "L1", "vector": {"file": "dirs/d_L1.json"}, "amount": 0.2,
                                      "gate": "U.lift"}, unit("two")], task, root, run=run)
    pb = edit.apply(pa, ops_b)[0]
    ops_c = V.resolve_layer_ops(pb, [{"op": "shift", "layer": "L1", "vector": {"file": "dirs/d_L1.json"}, "amount": 0.1,
                                      "gate": "U.two"}], task, root, run=run)
    return ops_a, ops_b, ops_c


# ---------------------------------------------------------------- one test per command

def test_history(sort_run):
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    out = op("history")
    assert out["base"] == st.base and out["active"] == vs[2] and out["head"] == vs[2]
    assert [x["id"] for x in out["layers"]] == [l["id"] for l in ls]
    x = out["layers"][1]
    assert (x["group"], x["name"], x["enabled"], x["verified_on"]) == ("g", "l1", True, vs[1])
    assert x["request"] == {"change": [{"member": "m", "direction": "decrease"}]} and x["verdict"]["passed"] is True
    assert x["unverified"] is False and x["in_active"] is True
    assert [v["version"] for v in out["versions"]] == vs
    assert (run / "results" / "history.json").exists()


def test_show(sort_run):
    task, pol, run, root = sort_run
    from armedit import versions as V
    _direction(root, "dirs/d_L2.json", "L2", 256, 2)
    ops = V.resolve_layer_ops(pol, [{"op": "shift", "layer": "L2", "vector": {"file": "dirs/d_L2.json"}, "amount": 0.3,
                                     "gate": "n5", "card": "D.L2.x"}] + OPS1, task, root, run=run)
    st, vs, ls = _stack(run, pol, ops)
    lid = ls[0]["id"]
    out = op("show", edit=lid[:6])                                  # a unique prefix is enough
    assert out["id"] == lid and out["request"] and out["verdict"]["passed"] is True
    assert out["ops"][0] == {"kind": "shift", "layer": "L2", "card": "D.L2.x", "gate": 5, "amount": 0.3}
    assert out["ops"][1]["kind"] == "bias" and out["ops"][1]["amount"] == -0.2
    names = {t["tensor"] for t in out["touched"]}
    assert names and all(t["max_abs_change"] > 0 and t["shape_before"] == t["shape_after"] for t in out["touched"])
    assert out["sources"] == [{"op": 0, "file": "dirs/d_L2.json", "sha256": ops[0]["vector_source"]["sha256"],
                               "matches": True}]
    _direction(root, "dirs/d_L2.json", "L2", 256, 99)              # the file changed after the edit was accepted
    out = op("show", edit=lid)
    assert out["sources"][0]["matches"] is False
    from armedit.ops import OpRefused
    with pytest.raises(OpRefused, match="no layer"):
        op("show", edit="e-nope")


def test_diff(sort_run):
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    out = op("diff", **{"from": vs[0], "to": vs[2]})
    assert out["added"] == [ls[0]["id"], ls[1]["id"]] and out["removed"] == []
    t = {x["tensor"]: x for x in out["tensors"]}
    assert t and all(x["max_abs_change"] > 0 for x in t.values())
    assert all(x["shape_before"] == x["shape_after"] for x in t.values())
    back = op("diff", **{"from": vs[2], "to": vs[1]})               # --to: any known version
    assert back["added"] == [] and back["removed"] == [ls[1]["id"]]
    assert op("diff", **{"from": vs[1]})["to"] == vs[2]             # --to defaults to the active version
    # a version that was active once but is no longer a prefix of the stack (index of known versions)
    op("disable", edit=ls[0]["id"])
    old = op("diff", **{"from": vs[2]})
    assert old["removed"] == [ls[0]["id"]] and old["added"] == []
    from armedit.ops import OpRefused
    with pytest.raises(OpRefused, match="unknown version"):
        op("diff", **{"from": "v-000000000000"})


def test_diff_add_unit(sort_run):
    """A layer that adds a unit changes tensor shapes: diff reports both shapes and the change over the shared part."""
    task, pol, run, root = sort_run
    a, b, c = _chain(task, pol, root, run)
    st, vs, ls = _stack(run, pol, a)
    out = op("diff", **{"from": vs[0], "to": vs[1]})
    grown = [x for x in out["tensors"] if x["shape_before"] != x["shape_after"]]
    assert grown and all(x["max_abs_change"] is not None for x in grown)


def test_show_replay_errors_only(sort_run, monkeypatch):
    """show reports a layer it can't replay (ValueError/KeyError) but doesn't hide other errors."""
    from armedit import versions as V
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1)

    def bad(exc):
        def f(*a, **k):
            raise exc
        return f
    monkeypatch.setattr(V, "policy_of", bad(KeyError("U.x")))
    assert "U.x" in op("show", edit=ls[0]["id"])["touched_error"]
    monkeypatch.setattr(V, "policy_of", bad(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        op("show", edit=ls[0]["id"])


def test_enable_disable(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    out = op("disable", edit=ls[0]["id"])
    want = V.version_id(st.base, [ls[1]["id"]])
    assert out["version"] == want and _load(run).active == want
    from armedit.ops.context import context
    ctx = context(TASK, None, run="runs/so100/sort")
    assert ctx["version"] == want and edit.identical(ctx["task"].load_policy(), edit.apply(pol, OPS2)[0])
    out = op("enable", edit=ls[0]["id"])
    assert out["version"] == vs[2] and _load(run).enabled_ids() == [ls[0]["id"], ls[1]["id"]]


def test_disable_marks_later_unverified(sort_run):
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2, [{"op": "bias", "layer": "L2", "unit": 6, "delta": 0.05}])
    out = op("disable", edit=ls[1]["id"])
    assert out["unverified"] == [ls[2]["id"]]
    s = _load(run)
    assert s.layers[2].get("unverified") is True and not s.layers[0].get("unverified")
    assert yaml.safe_load(s.path.read_text())["layers"][2]["unverified"] is True
    h = {x["id"]: x for x in op("history")["layers"]}
    assert h[ls[2]["id"]]["unverified"] is True and h[ls[0]["id"]]["unverified"] is False
    # back on the exact stack the layer was verified on: no longer unverified
    op("enable", edit=ls[1]["id"])
    assert not _load(run).layers[2].get("unverified")
    # disabling the first layer marks both later enabled layers
    out = op("disable", edit=ls[0]["id"])
    assert out["unverified"] == [ls[1]["id"], ls[2]["id"]]


def test_disable_refuses_dependents(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    a, b, c = _chain(task, pol, root, run)
    st, vs, ls = _stack(run, pol, a, b, c)
    with pytest.raises(OpRefused) as e:
        op("disable", edit=ls[0]["id"])
    msg = str(e.value.code)
    assert ls[1]["id"] in msg and ls[2]["id"] in msg and "revert" in msg
    assert _load(run).active == vs[3]                                # nothing changed
    op("disable", edit=ls[2]["id"])                                  # the last one: no dependents
    op("disable", edit=ls[1]["id"])
    op("disable", edit=ls[0]["id"])
    with pytest.raises(OpRefused, match="U.two is added by disabled layer"):
        op("enable", edit=ls[2]["id"])                               # it needs B's unit: refused, nothing saved
    assert not _load(run).layers[2]["enabled"]


def test_revert(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    a, b, c = _chain(task, pol, root, run)
    st, vs, ls = _stack(run, pol, OPS1, a, b, c)
    out = op("revert", edit=ls[1]["id"])                             # its dependents go with it
    s = _load(run)
    assert [x["enabled"] for x in s.layers] == [True, False, False, False]
    assert out["version"] == s.active == vs[1] == V.version_id(st.base, [ls[0]["id"]])
    assert out["disabled"] == [ls[1]["id"], ls[2]["id"], ls[3]["id"]]


def test_checkout_prefix_only(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    assert op("checkout", version=vs[1])["version"] == vs[1] and _load(run).active == vs[1]
    from armedit.ops.context import context
    assert edit.identical(context(TASK, None, run="runs/so100/sort")["task"].load_policy(), edit.apply(pol, OPS1)[0])
    with pytest.raises(OpRefused) as e:
        op("checkout", version="v-000000000000")
    msg = str(e.value.code)
    assert all(v in msg for v in vs) and "prefix" in msg
    # enable/disable/revert while an earlier version is checked out: refused, naming the head
    for name in ("disable", "enable", "revert"):
        with pytest.raises(OpRefused) as e:
            op(name, edit=ls[0]["id"])
        assert "an earlier version is checked out" in str(e.value.code) and f"checkout --version {vs[2]}" in str(e.value.code)
    assert op("checkout", version=vs[2])["version"] == vs[2]


def test_merge_refuses_unverified(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    op("disable", edit=ls[0]["id"])
    out_file = root / "out" / "merged.pt"
    with pytest.raises(OpRefused) as e:
        op("merge", out=str(out_file))
    assert ls[1]["id"] in str(e.value.code) and "verify" in str(e.value.code) and not out_file.exists()
    out = op("merge", out=str(out_file), force_reason="demo only")
    man = json.loads(Path(str(out_file) + ".manifest.json").read_text())
    assert man["forced"] == "demo only" and man["unverified"] == [ls[1]["id"]]
    assert out["manifest"] == str(out_file.resolve()) + ".manifest.json" and out["out"] == str(out_file.resolve())


def test_merged_file_equals_effective_policy(sort_run):
    from armedit import versions as V
    from armedit.task import policy_hash
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    out = op("merge", out="merged.pt")                               # relative: the current folder
    f = root / "merged.pt"
    eff, ver, _ = V.effective_policy(run, pol, _load(run))
    assert edit.identical(load_torch(f), eff)
    man = json.loads((root / "merged.pt.manifest.json").read_text())
    assert man == {"base": st.base, "base_source": man["base_source"], "version": ver, "weights_hash": policy_hash(eff),
                   "layers": [{"id": l["id"], "group": "g", "name": l["name"], "request": l["request"]} for l in ls]}
    assert man["base_source"] and out["version"] == ver
    assert out["out"] == str(f.resolve()) and out["manifest"] == str(f.resolve()) + ".manifest.json"   # absolute


# ---------------------------------------------------------------- verify (real rollouts, screen seeds)

def _example_ws(tmp_path, monkeypatch):
    from armedit.workspace import init_workspace
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    ws = init_workspace(tmp_path / "ws")
    shutil.copytree(SORT_RUN / "bank", ws.run_dir(TASK) / "bank")
    return ws


def test_verify(tmp_path, monkeypatch):
    from armedit import versions as V
    from armedit import workflow as W
    from armedit.ops import OpRefused, run_op
    ws = _example_ws(tmp_path, monkeypatch)
    monkeypatch.setattr(W, "seeds", lambda ctx, name: list(ctx["task"].seeds["screen" if name == "val_rollouts" else name]))
    run = ws.run_dir(TASK)
    g = run / "groups" / "release_height"
    from armedit.ops.context import context
    context(TASK, ws)                                               # creates the stack
    st = V.Stack.load(run)
    # a layer S that leaves the weights as they are (delta 0), then the example edit checked and accepted on it
    s = st.append(V.make_layer(st.active, [{"op": "bias", "layer": "L2", "unit": 3, "delta": 0.0}], group="g", name="s"))
    st.save()
    chk = run_op("edit-check", TASK, ws, group="release_height", name="lower_release", random=2, save=True)
    assert chk["passed"], chk["failed"]
    acc = run_op("edit-accept", TASK, ws, group="release_height", name="lower_release")
    lid = acc["accepted"]
    status_before = (g / "status.yaml").read_text(encoding="utf8")
    run_op("disable", TASK, ws, edit=s["id"])
    assert V.Stack.load(run).layers[1].get("unverified") is True
    with pytest.raises(OpRefused, match="unverified"):
        run_op("merge", TASK, ws, out=str(tmp_path / "m.pt"))
    out = run_op("verify", TASK, ws, edit=lid, random=2)
    st = V.Stack.load(run)
    assert out["passed"] is True and out["ops_match"] is True
    assert out["checked_on"] == V.version_id(st.base, []) and out["verified_on"] == st.active
    assert st.layers[1]["verified_on"] == st.active and not st.layers[1].get("unverified")
    assert (g / "status.yaml").read_text(encoding="utf8") == status_before        # the workflow position is kept
    assert f"verify {lid}" in (g / "decisions.md").read_text(encoding="utf8")
    run_op("merge", TASK, ws, out=str(tmp_path / "m.pt"))                       # verified: merge goes through
    # a later change to the stack below it marks it unverified again (verified_on no longer a version of it)
    run_op("enable", TASK, ws, edit=s["id"])
    assert V.Stack.load(run).layers[1].get("unverified") is True


# ---------------------------------------------------------------- folded in from the Task 2 review

def test_context_base_mismatch_is_a_refusal(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    _stack(run, pol, OPS1)
    sy = run / "versions" / "stack.yaml"
    d = yaml.safe_load(sy.read_text())
    from armedit import versions as V
    d["base"], d["layers"] = "base:000000000000", []
    d["active"] = V.version_id("base:000000000000", [])
    sy.write_text(yaml.safe_dump(d, sort_keys=False))
    with pytest.raises(OpRefused) as e:
        op("history")
    msg = str(e.value.code)
    assert "this run's stack was built on base base:000000000000" in msg and "retrained?" in msg
    assert "versions" in msg


def test_accept_refuses_checked_out(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    op("checkout", version=vs[1])
    d = run / "groups" / "g" / "edits" / "new"
    d.mkdir(parents=True)
    (d / "layer.json").write_text(json.dumps({"parent": vs[1], "ops": OPS2[:1], "verdict": {"passed": True}}))
    with pytest.raises(OpRefused) as e:
        op("edit-accept", group="g", name="new")
    assert "an earlier version is checked out" in str(e.value.code) and vs[2] in str(e.value.code)
    assert len(_load(run).layers) == 2


def test_edit_undo_group_layer(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1, OPS2)
    # a candidate checked on vs[1] (still a version of the stack, not the active one): undone against vs[1]
    p1 = edit.apply(pol, OPS1)[0]
    ops = [{"op": "bias", "layer": "L2", "unit": 7, "delta": 0.4}]
    log = edit.apply(p1, ops)[1]
    d = run / "groups" / "g" / "edits" / "cand"
    d.mkdir(parents=True)
    (d / "layer.json").write_text(json.dumps({"parent": vs[1], "ops": ops}))
    (d / "edit_log.json").write_text(json.dumps({"ops": log}, default=float))
    out = op("edit-undo", name="cand", group="g")
    assert out["restored_matches_original"] is True and Path(out["saved"]).resolve().parent == d.resolve()
    # an accepted layer: undone with disable / revert
    d2 = run / "groups" / "g" / "edits" / "l1"
    d2.mkdir(parents=True)
    (d2 / "layer.json").write_text(json.dumps({"parent": vs[1], "ops": OPS2}))
    (d2 / "edit_log.json").write_text(json.dumps({"ops": edit.apply(p1, OPS2)[1]}, default=float))
    with pytest.raises(OpRefused) as e:
        op("edit-undo", name="l1", group="g")
    assert f"disable --edit {ls[1]['id']}" in str(e.value.code) and "revert" in str(e.value.code)
    # an accepted layer that is already disabled: says so, and points to enable / revert
    op("disable", edit=ls[1]["id"])
    with pytest.raises(OpRefused) as e:
        op("edit-undo", name="l1", group="g")
    msg = str(e.value.code)
    assert "already disabled" in msg and f"enable --edit {ls[1]['id']}" in msg and "revert" in msg
    assert "`disable --edit" not in msg
    op("enable", edit=ls[1]["id"])
    # a parent that is not a version of the stack
    (d / "layer.json").write_text(json.dumps({"parent": "v-000000000000", "ops": ops}))
    with pytest.raises(OpRefused, match="not a version of the current stack"):
        op("edit-undo", name="cand", group="g")


# ---------------------------------------------------------------- final-review fixes

def _candidate(run, name, parent, ops, passed=True, request=None):
    d = run / "groups" / "g" / "edits" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "layer.json").write_text(json.dumps({"parent": parent, "ops": ops, "request": request,
                                              "verdict": {"passed": passed, "failed": [] if passed else ["goal:m"]}}))
    return d


def test_forced_layer_is_unverified(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1)
    _candidate(run, "f", vs[1], OPS2, passed=False)
    lid = op("edit-accept", group="g", name="f", force_reason="the user wants it anyway")["accepted"]
    x = _load(run).layers[1]
    assert x["id"] == lid and x.get("verified_on") is None and x.get("unverified") is True
    assert op("history")["layers"][1]["unverified"] is True
    with pytest.raises(OpRefused, match="unverified"):
        op("merge", out=str(root / "m.pt"))
    out = op("merge", out=str(root / "m.pt"), force_reason="demo")
    man = json.loads((root / "m.pt.manifest.json").read_text())
    rows = {r["id"]: r for r in man["layers"]}
    assert rows[lid]["forced"] == "the user wants it anyway" and "forced" not in rows[ls[0]["id"]]
    assert out["forced_layers"] == [{"id": lid, "forced": "the user wants it anyway"}]
    # a later toggle below it doesn't clear it (it was never verified)
    op("disable", edit=ls[0]["id"])
    op("enable", edit=ls[0]["id"])
    assert _load(run).layers[1].get("unverified") is True


def test_failed_verify_marks_unverified(sort_run, monkeypatch):
    from armedit import workflow as W
    task, pol, run, root = sort_run
    req = {"change": [{"member": "m", "direction": "decrease"}]}
    st, vs, ls = _stack(run, pol, OPS1)
    d = run / "groups" / "g" / "edits" / "l0"
    d.mkdir(parents=True)
    (d / "request.yaml").write_text(yaml.safe_dump(req))
    (d / "plan.yaml").write_text(yaml.safe_dump({"ops": OPS1}))
    monkeypatch.setattr(W, "edit_check", lambda ctx, args: {"passed": False, "failed": ["goal:m"], "weak_checks": [],
                                                           "effects_val": {}, "checks": {}})
    out = op("verify", edit=ls[0]["id"])
    x = _load(run).layers[0]
    assert out["passed"] is False and out["unverified"] is True
    assert x.get("unverified") is True and x.get("verified_on") is None


def test_accept_refuses_layer_that_does_not_replay(sort_run):
    from armedit.ops import OpRefused
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1)
    _candidate(run, "bad", vs[1], [{"op": "bias", "layer": "L2", "unit": 99999, "delta": 0.1}])
    before = sorted(p.name for p in (run / "versions" / "layers").iterdir())
    with pytest.raises(OpRefused, match="nothing changed"):
        op("edit-accept", group="g", name="bad")
    s = _load(run)
    assert len(s.layers) == 1 and s.active == vs[1]
    assert sorted(p.name for p in (run / "versions" / "layers").iterdir()) == before


def test_merge_refuses_versions_dir_and_base_file(sort_run, monkeypatch):
    from armedit.ops import OpRefused
    from armedit.policy import save_torch
    from armedit.task import Task
    task, pol, run, root = sort_run
    base_file = root / "models" / "base.pt"
    base_file.parent.mkdir()
    save_torch(pol, base_file)
    monkeypatch.setattr(Task, "policy_file", lambda self: base_file)
    _stack(run, pol, OPS1)
    with pytest.raises(OpRefused, match="versions"):
        op("merge", out=str(run / "versions" / "m.pt"))
    with pytest.raises(OpRefused, match="base"):
        op("merge", out=str(base_file))
    assert edit.identical(load_torch(base_file), pol)


def test_manifests_travel(sort_run, monkeypatch):
    """A base policy file with a manifest next to it: the new stack records it, and merge carries it on."""
    from armedit.policy import save_torch
    from armedit.task import Task
    task, pol, run, root = sort_run
    base_file = root / "models" / "merged_before.pt"
    base_file.parent.mkdir()
    save_torch(pol, base_file)
    earlier = {"base": "base:aaaaaaaaaaaa", "layers": [{"id": "e-111111111111", "request": "lower"}],
               "version": "v-222222222222"}
    Path(str(base_file) + ".manifest.json").write_text(json.dumps(earlier))
    monkeypatch.setattr(Task, "policy_file", lambda self: base_file)
    op("history")                                                   # the first command creates the stack
    assert _load(run).meta["base_manifest"] == earlier
    op("merge", out=str(root / "out.pt"))
    assert json.loads((root / "out.pt.manifest.json").read_text())["base_manifest"] == earlier


def test_merge_carries_imported_history(sort_run):
    from armedit.policy import save_torch
    task, pol, run, root = sort_run
    (run / "base").mkdir()
    save_torch(pol, run / "base" / "current.pt")
    (run / "base" / "versions.json").write_text(json.dumps([{"version": 1, "edit": "old"}]))
    op("merge", out=str(root / "out.pt"))
    man = json.loads((root / "out.pt.manifest.json").read_text())
    assert man["base_manifest"] == {"history": [{"version": 1, "edit": "old"}]}


def test_missing_merged_base_is_a_refusal(sort_run):
    from armedit.ops import OpRefused
    from armedit.policy import save_torch
    task, pol, run, root = sort_run
    (run / "base").mkdir()
    save_torch(pol, run / "base" / "current.pt")
    op("history")                                                   # imported once as a merged base
    (run / "base" / "current.pt").unlink()
    with pytest.raises(OpRefused, match="current.pt"):
        op("history")


def test_cache_sidecar_not_a_dict(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1)
    _, ver, path = V.effective_policy(run, pol, _load(run))
    path.with_suffix(".json").write_text("[1, 2]")
    eff, _, _ = V.effective_policy(run, pol, _load(run))
    assert edit.identical(eff, edit.apply(pol, OPS1)[0])
    assert isinstance(json.loads(path.with_suffix(".json").read_text()), dict)


def test_results_and_log_record_the_version(sort_run):
    task, pol, run, root = sort_run
    st, vs, ls = _stack(run, pol, OPS1)
    out = op("history")
    assert "version" not in out                                     # the returned (golden-compared) result is unchanged
    assert json.loads((run / "results" / "history.json").read_text())["version"] == vs[1]
    last = json.loads((run / "log.jsonl").read_text().strip().splitlines()[-1])
    assert last["command"] == "history" and last["version"] == vs[1]
