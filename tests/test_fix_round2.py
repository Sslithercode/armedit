"""Fix round 2 (docs/superpowers/plans/2026-12-11-armedit-method-fixes.md, Task 5): U-gated subsets, pure-detector
cards, the gate crosstalk check, probe --zero-units, final-eval for cards added later.

    uv run python -m pytest tests/test_fix_round2.py -q
"""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from armedit import behavior as B
from armedit import edit
from armedit.analysis import probe as _REAL_PROBE

HERE = Path(__file__).resolve().parent
SORT_RUN = HERE / "fixtures" / "so100_sort_run"


@pytest.fixture
def sort_task(monkeypatch, tmp_path_factory):
    from armedit.task import Task
    cwd = tmp_path_factory.mktemp("sort_cwd")
    shutil.copytree(SORT_RUN, cwd / "runs" / "so100" / "sort")
    monkeypatch.chdir(cwd)
    return Task("so100/sort")


class _Runner:
    """No rollouts: every edit is applied (so a missing U.<name> gate raises as in the real runner) and recorded."""

    def __init__(self, pol):
        self.base, self.runs, self.n_stats = pol, [], 0

    def stats(self, seeds, spec=None, ops=None):
        self.n_stats += 1
        if ops:
            edit.apply(self.base, ops)
            self.runs.append(ops)
        return {"mean_return": 1.0, "beh_red_x": 0.0, "outcome_success": 1.0}

    def many_edits(self, seeds, edits):
        return [self.stats(seeds, None, ops) for ops in edits]


@pytest.fixture
def scratch(tmp_path, sort_task, monkeypatch):
    """A run folder with the sort state bank and a group `place` (step 1 passed); open_group returns a runner that
    applies edits without rollouts."""
    from armedit import workflow as W
    from armedit.checks import thresholds
    (tmp_path / "bank").mkdir()
    for f in ("train.npz", "val.npz"):
        shutil.copy(SORT_RUN / "bank" / f, tmp_path / "bank" / f)
    gdir = B.group_dir(tmp_path, "place")
    m = {"name": "red_x", "metric": "land_dx_red", "change": "absolute", "goal_size": 0.03,
         "targets": ["Rotation", "Pitch", "Elbow", "Wrist_Pitch"]}
    B.write_yaml(gdir / "group.yaml", {"name": "place", "goal_size": 0.03, "members": [m]})
    B.record(gdir, "1_group", True, {}, "localize")
    runner = _Runner(sort_task.load_policy())
    monkeypatch.setattr(B, "ABSOLUTE", {"red_x"})

    def fake_open(ctx, name, need=None, force=None):
        gd = B.group_dir(ctx["run"], name)
        return gd, B.load_group(gd), runner
    monkeypatch.setattr(W, "open_group", fake_open)
    ctx = {"task": sort_task, "run": tmp_path, "T": thresholds(tmp_path), "argv": []}
    return SimpleNamespace(gdir=gdir, ctx=ctx, runner=runner, tmp=tmp_path, W=W)


_BLUE = {"layer": "L1", "detector": {"terms": {"holding": 1, "block_is_red": -1}, "bias": -0.5, "sharpness": 2},
         "action": {"shift": {"vector": {"n0": 0.1}}}, "amount": 1.0}


def _design(sc, name, amount=1.0):
    spec = {**_BLUE, "amount": amount}
    sc.W.design_unit(sc.ctx, SimpleNamespace(group="place", name=name, spec=json.dumps(spec),
                                             intended="carry_blue == 1", member="red_x", meaning=None, save=True,
                                             force_reason=None, reuse_scope=None))


def _direction_card(sc, cid="D.L1.x", n=256):
    v = np.zeros(n)
    v[0] = 0.05
    f = sc.tmp / f"{cid}.json"
    f.write_text(json.dumps({"layer": "L1", "vector": v.tolist()}))
    B.write_yaml(B.card_path(sc.gdir, cid), {"id": cid, "kind": "direction", "direction_layer": "L1", "layer": "L1",
                                             "variable": "grip_x", "direction_file": str(f)})
    return str(f)


def _edit(sc, ops, cards, name="e"):
    d = sc.gdir / "edits" / name
    d.mkdir(parents=True, exist_ok=True)
    B.write_yaml(d / "request.yaml", {"request": "x", "change": [{"member": "red_x", "direction": "increase",
                                                                  "size": 0.03}], "keep": []})
    B.write_yaml(d / "plan.yaml", {"ops": ops, "cards": cards, "prediction": {"red_x": 0.03}})
    return SimpleNamespace(group="place", name=name, force_reason=None, approved_by="assumed", random=2, save=False)


_ADD = {"op": "add_unit", "card": "U.x", "name": "x", **_BLUE}


# ---------------------------------------------------------------- U-gated shifts in per-card runs

def test_plan_check_u_gated_shift_runs(scratch):
    sc = scratch
    _design(sc, "x")
    f = _direction_card(sc)
    shift = {"op": "shift", "layer": "L1", "card": "D.L1.x", "vector": {"file": f}, "amount": 1.0, "gate": "U.x"}
    # the plan's own add_unit at amount 0.5: the direction card's single run gets it at amount 0 (only its detector)
    out = sc.W.plan_check(sc.ctx, _edit(sc, [{**_ADD, "amount": 0.5}, shift], ["U.x", "D.L1.x"]))
    assert "checks" in out
    singles = [ops for ops in sc.runner.runs if any(o["op"] == "shift" for o in ops)]
    d_alone = [ops for ops in singles if len(ops) == 2 and ops[0]["op"] == "add_unit"]
    assert any(ops[0]["name"] == "x" and ops[0]["amount"] == 0.0 for ops in d_alone), sc.runner.runs
    full = [ops for ops in sc.runner.runs if len(ops) == 2 and ops[0]["amount"] == 0.5]
    assert full, sc.runner.runs
    # no add_unit in the plan at all: the group's U.x card, at amount 0
    sc.runner.runs.clear()
    B.write_yaml(B.card_path(sc.gdir, "D.L1.y"), {"id": "D.L1.y", "kind": "direction", "direction_layer": "L1",
                                                  "layer": "L1"})
    sc.W.plan_check(sc.ctx, _edit(sc, [shift, {"op": "shift", "layer": "L1", "card": "D.L1.y", "vector": {"n1": 0.1},
                                               "amount": 1.0}], ["D.L1.x", "D.L1.y"]))
    assert all(ops[0]["op"] == "add_unit" and ops[0]["amount"] == 0.0 for ops in sc.runner.runs
               if any(o.get("gate") == "U.x" for o in ops))
    assert any(o.get("gate") == "U.x" for ops in sc.runner.runs for o in ops)


def test_cards_hold_u_gated(scratch):
    sc = scratch
    _design(sc, "x")
    f = _direction_card(sc)
    shift = {"op": "shift", "layer": "L1", "card": "D.L1.x", "vector": {"file": f}, "amount": 1.0, "gate": "U.x"}
    out = sc.W.edit_check(sc.ctx, _edit(sc, [shift], ["D.L1.x"]))
    rows = B.status(sc.gdir)["checkpoints"]["8_edit"]["checks"]["cards_hold"]
    assert rows["value"] == "1/1", rows
    assert "cards_hold" not in out["failed"]
    # with the add_unit in the plan (amount 0): the same
    out = sc.W.edit_check(sc.ctx, _edit(sc, [{**_ADD, "amount": 0.0}, shift], ["U.x", "D.L1.x"], name="e2"))
    assert B.status(sc.gdir)["checkpoints"]["8_edit"]["checks"]["cards_hold"]["value"] == "1/1"


# ---------------------------------------------------------------- pure-detector cards

def test_coupling_pure_detector_not_applicable(scratch):
    sc = scratch
    _design(sc, "d", amount=0.0)
    out = sc.W.coupling(sc.ctx, SimpleNamespace(group="place", cand="U.d", force_reason=None, null=3, comp_episodes=2))
    assert out["not_applicable"] == "pure detector: amount 0 changes nothing downstream (silent_check)"
    assert sc.runner.n_stats == 0
    card = B.load_card(sc.gdir, "U.d")
    assert card["coupling"]["not_applicable"] == out["not_applicable"]
    cp = B.status(sc.gdir)["checkpoints"]
    assert cp["4_coupling"]["checks"]["U.d"]["ok"] and cp["4_coupling"]["passed"]
    assert cp["5_sensitivity"]["checks"]["U.d"]["ok"] and cp["5_sensitivity"]["passed"]
    assert "not applicable" in json.dumps(cp["5_sensitivity"]["checks"]["U.d"]["value"])
    # re-designed with an action amount: coupling / sensitivity are needed again
    _design(sc, "d", amount=1.0)
    cp = B.status(sc.gdir)["checkpoints"]
    assert not cp["4_coupling"]["checks"]["U.d"]["ok"] and not cp["5_sensitivity"]["checks"]["U.d"]["ok"]


# ---------------------------------------------------------------- gate crosstalk, order independence

def _typical(pol, train, j):
    from armedit import analysis
    a = analysis.forward(pol, train)[1]["L1"][:, j]
    on = a > analysis.fire_threshold(a)
    return float(a[on].mean())


def _two_gate_plan(sc, leak):
    for cid in ("D.L1.a", "D.L1.b"):
        B.write_yaml(B.card_path(sc.gdir, cid), {"id": cid, "kind": "direction", "direction_layer": "L1", "layer": "L1"})
    a = {"op": "shift", "layer": "L1", "card": "D.L1.a", "vector": {"n0": 0.1, "n35": leak}, "amount": -0.2,
         "gate": "n198", "gate_norm": 2.0}
    b = {"op": "shift", "layer": "L1", "card": "D.L1.b", "vector": {"n1": 0.1}, "amount": -0.3, "gate": "n35"}
    return [a, b]


def test_gate_crosstalk_fails_and_passes(scratch):
    from armedit import bank
    sc = scratch
    pol = sc.runner.base
    out = sc.W.plan_check(sc.ctx, _edit(sc, _two_gate_plan(sc, 1.6), ["D.L1.a", "D.L1.b"]))
    ca, cb = out["checks"]["gate_crosstalk:D.L1.a"], out["checks"]["gate_crosstalk:D.L1.b"]
    assert not ca["ok"] and cb["ok"]
    assert "gate_crosstalk:D.L1.a" in out["failed"] and "gate_crosstalk:D.L1.b" not in out["failed"]
    train = bank.load(sc.tmp, "train")["obs"]
    t35, t198 = _typical(pol, train, 35), _typical(pol, train, 198)
    h = ca["value"]["n35"]
    assert h["component"] == pytest.approx(1.6) and h["effective_amount"] == pytest.approx(-0.1)
    assert h["typical_on_activity"] == pytest.approx(t35, rel=1e-3)          # stored rounded (B._plain)
    assert h["gate_typical_on_activity"] == pytest.approx(t198, rel=1e-3)
    # the shift h sees while the gate is on: component x effective amount x the gate's own on-activity
    assert h["ratio"] == pytest.approx(1.6 * 0.1 * t198 / t35, rel=1e-3)
    assert ca["value"]["max"] == pytest.approx(h["ratio"]) and h["ratio"] > 0.05
    assert "moves the other gate n35" in ca["value"]["why"] and "--zero-units" in ca["value"]["why"]
    assert "leaks into" in out["next"] and "op order" in out["next"]
    # no component on the other gate: passes
    out = sc.W.plan_check(sc.ctx, _edit(sc, _two_gate_plan(sc, 0.0), ["D.L1.a", "D.L1.b"]))
    assert out["checks"]["gate_crosstalk:D.L1.a"]["ok"] and out["checks"]["gate_crosstalk:D.L1.b"]["ok"]
    # one gate only: no crosstalk check at all
    out = sc.W.plan_check(sc.ctx, _edit(sc, _two_gate_plan(sc, 1.6)[:1], ["D.L1.a"]))
    assert not [k for k in out["checks"] if k.startswith("gate_crosstalk")]


def test_order_independent_recorded(scratch):
    sc = scratch
    out = sc.W.plan_check(sc.ctx, _edit(sc, _two_gate_plan(sc, 1.6), ["D.L1.a", "D.L1.b"]))
    c = out["checks"]["order_independent"]
    assert c["ok"] is True and c["value"]["max_relative_difference"] > 1e-6 and c["value"]["within_tolerance"] is False
    assert "order_independent" not in out["failed"]
    out = sc.W.plan_check(sc.ctx, _edit(sc, _two_gate_plan(sc, 0.0), ["D.L1.a", "D.L1.b"]))
    c = out["checks"]["order_independent"]
    assert c["ok"] is True and c["value"]["max_relative_difference"] <= 1e-6 and c["value"]["within_tolerance"] is True


# ---------------------------------------------------------------- probe --zero-units

def test_probe_zero_units(sort_task, tmp_path, monkeypatch):
    from armedit import analysis, bank
    pol = sort_task.load_policy()
    tr, va = bank.load(SORT_RUN, "train")["obs"], bank.load(SORT_RUN, "val")["obs"]
    plain = analysis.probe(pol, tr, va, sort_task.variables, "L1", "grip_x", n_random=2, min_r2=0.0)
    top = sorted(range(len(plain["shift_vector"]["vector"])), key=lambda i: -abs(plain["shift_vector"]["vector"][i]))[:2]
    res = analysis.probe(pol, tr, va, sort_task.variables, "L1", "grip_x", n_random=2, min_r2=0.0, zero_units=top)
    sv = res["shift_vector"]
    assert all(sv["vector"][i] == 0.0 and sv["vector_all"][i] == 0.0 for i in top)
    assert all(plain["shift_vector"]["vector"][i] != 0.0 for i in top)
    others = [i for i in range(len(sv["vector"])) if i not in top]
    assert all(sv["vector"][i] == plain["shift_vector"]["vector"][i] for i in others)
    assert res["zero_units"] == sorted(top) and sv["zero_units"] == sorted(top)
    # the command: parsed, passed on, in the settings hash and on the card
    from armedit.ops import run_op
    from armedit.workspace import init_workspace
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    seen = []
    fake = {"layer": "L1", "used_beyond_random": True, "probe": 0.9, "metric": "r2", "best_single_neuron": "n0",
            "best_single_score": 0.5, "stored_as_direction": True, "remove_direction_score": 0.1,
            "remove_random_direction_score": 0.8, "null_kind": "random", "states": 10,
            "direction_spec": {"layer": "L1", "vector": [1.0, 0.0]},
            "shift_vector": {"layer": "L1", "vector_all": [0.2, 0.1], "r2": [0.95, 0.5], "vector": [0.2, 0.0]}}
    monkeypatch.setattr(analysis, "probe", lambda *a, **k: (seen.append(k), json.loads(json.dumps(fake)))[1])
    monkeypatch.setattr(bank, "load", lambda *a, **k: {"obs": np.zeros((4, 23), dtype=np.float32)})
    ws = init_workspace(tmp_path / "ws", examples=False)
    a = run_op("probe", "so100/sort", ws, variable="red_x", layer="L1")
    b = run_op("probe", "so100/sort", ws, variable="red_x", layer="L1", zero_units="n198,35", group="placement",
               member="m", cand="D.L1.z", save=True)
    assert seen[0].get("zero_units") is None and seen[1]["zero_units"] == [35, 198]
    assert a["shift_vector_file"] != b["shift_vector_file"]
    assert b["settings"]["zero_units"] == [35, 198] and "zero_units" not in a["settings"]
    import yaml
    assert yaml.safe_load(Path(b["saved_card"]).read_text())["zero_units"] == [35, 198]
    with pytest.raises(SystemExit, match="zero-units"):
        run_op("probe", "so100/sort", ws, variable="red_x", layer="L1", zero_units="n9999")


# ---------------------------------------------------------------- final-eval for cards added later

def test_final_eval_new_cards_only(scratch, monkeypatch):
    sc = scratch
    calls = []

    def fake_held_out(ctx, pol, card, mech):
        calls.append(card["id"])
        return {"passed": True, "failed": [], "test": {}, "val": {}}
    monkeypatch.setattr(sc.W, "_direction_held_out", fake_held_out)

    def dcard(cid):
        B.write_yaml(B.card_path(sc.gdir, cid), {"id": cid, "kind": "direction", "direction_layer": "L1", "layer": "L1",
                                                 "mechanism": {"red_x": {"kind": "direction", "verified": True}}})
    args = SimpleNamespace(group="place", force_reason=None)
    dcard("D.L1.a")
    out = sc.W.group_final_eval(sc.ctx, args)
    assert calls == ["D.L1.a"] and out["of"] == 1
    dcard("D.L1.b")
    out = sc.W.group_final_eval(sc.ctx, args)
    assert calls == ["D.L1.a", "D.L1.b"]
    assert [r["cand"] for r in out["rows"]] == ["D.L1.b"]
    assert B.load_card(sc.gdir, "D.L1.b")["held_out"]["red_x"]["passed"] is True
    fe = B.status(sc.gdir)["final_evals"][out["version"]]
    assert fe["passed"] == 2 and fe["of"] == 2
    # nothing new: refused, nothing re-run
    with pytest.raises(SystemExit, match="already"):
        sc.W.group_final_eval(sc.ctx, args)
    assert calls == ["D.L1.a", "D.L1.b"]


def test_crosstalk_reverse_order_u_gates(scratch):
    """Reverse order only; each add_unit moved just before the first op that uses its unit (recorded); appended units
    compared by name, so a plan without crosstalk is within tolerance."""
    sc = scratch
    _design(sc, "x")
    _design(sc, "y")
    f = _direction_card(sc)
    B.write_yaml(B.card_path(sc.gdir, "D.L1.y"), {"id": "D.L1.y", "kind": "direction", "direction_layer": "L1",
                                                  "layer": "L1"})
    ops = [{**_ADD, "amount": 0.0},
           {"op": "shift", "layer": "L1", "card": "D.L1.x", "vector": {"file": f}, "amount": 1.0, "gate": "U.x"},
           {"op": "add_unit", "card": "U.y", "name": "y", **_BLUE, "amount": 0.0},
           {"op": "shift", "layer": "L1", "card": "D.L1.y", "vector": {"n1": 0.1}, "amount": 1.0, "gate": "U.y"}]
    out = sc.W.plan_check(sc.ctx, _edit(sc, ops, ["U.x", "D.L1.x", "U.y", "D.L1.y"]))
    c = out["checks"]["order_independent"]["value"]
    assert c["add_units_moved_before_first_use"] == ["y", "x"]
    assert c["within_tolerance"] is True, c
    assert out["checks"]["gate_crosstalk:D.L1.x"]["ok"] and out["checks"]["gate_crosstalk:D.L1.y"]["ok"]


def test_order_rel_tol_from_thresholds(scratch):
    sc = scratch
    assert sc.ctx["T"]["order_rel_tol"] == 1e-6
    sc.ctx["T"]["order_rel_tol"] = 10.0
    out = sc.W.plan_check(sc.ctx, _edit(sc, _two_gate_plan(sc, 1.6), ["D.L1.a", "D.L1.b"]))
    c = out["checks"]["order_independent"]
    assert c["value"]["within_tolerance"] is True and "10.0" in c["need"]
    assert "add_units_moved_before_first_use" not in c["value"]


def test_pure_detector_stale_when_op_changes(scratch):
    sc = scratch
    _design(sc, "d", amount=0.0)
    sc.W.coupling(sc.ctx, SimpleNamespace(group="place", cand="U.d", force_reason=None, null=3, comp_episodes=2))
    assert B.status(sc.gdir)["checkpoints"]["4_coupling"]["checks"]["U.d"]["ok"]
    # the same amount 0, another detector: the recorded not-applicable no longer holds
    spec = {**_BLUE, "amount": 0.0, "detector": {**_BLUE["detector"], "bias": -0.6}}
    sc.W.design_unit(sc.ctx, SimpleNamespace(group="place", name="d", spec=json.dumps(spec), intended="carry_blue == 1",
                                             member="red_x", meaning=None, save=True, force_reason=None,
                                             reuse_scope=None))
    cp = B.status(sc.gdir)["checkpoints"]
    assert not cp["4_coupling"]["checks"]["U.d"]["ok"] and not cp["5_sensitivity"]["checks"]["U.d"]["ok"]


def _final_eval_setup(sc, monkeypatch):
    calls = []

    def fake_held_out(ctx, pol, card, mech):
        calls.append(card["id"])
        return {"passed": True, "failed": [], "test": {}, "val": {}}
    monkeypatch.setattr(sc.W, "_direction_held_out", fake_held_out)

    def dcard(cid, meaning=None):
        B.write_yaml(B.card_path(sc.gdir, cid), {"id": cid, "kind": "direction", "direction_layer": "L1", "layer": "L1",
                                                 "mechanism": {"red_x": {"kind": "direction", "verified": True,
                                                                         "meaning": meaning}}})
    return calls, dcard, SimpleNamespace(group="place", force_reason=None)


def test_final_eval_ledger_in_status(scratch, monkeypatch):
    sc = scratch
    calls, dcard, args = _final_eval_setup(sc, monkeypatch)
    dcard("D.L1.a")
    out = sc.W.group_final_eval(sc.ctx, args)
    fe = B.status(sc.gdir)["final_evals"][out["version"]]
    assert fe["evaluated"] == ["D.L1.a:red_x"] and out["version_total"] == {"passed": 1, "of": 1}
    # deleted and re-created (no held_out in the card file any more): the ledger says it was evaluated
    B.card_path(sc.gdir, "D.L1.a").unlink()
    dcard("D.L1.a")
    dcard("D.L1.b")
    out = sc.W.group_final_eval(sc.ctx, args)
    assert calls == ["D.L1.a", "D.L1.b"] and [r["cand"] for r in out["rows"]] == ["D.L1.b"]
    assert out["version_total"] == {"passed": 2, "of": 2}
    assert B.status(sc.gdir)["final_evals"][out["version"]]["evaluated"] == ["D.L1.a:red_x", "D.L1.b:red_x"]


def test_final_eval_changed_card_reported(scratch, monkeypatch):
    sc = scratch
    calls, dcard, args = _final_eval_setup(sc, monkeypatch)
    dcard("D.L1.a")
    sc.W.group_final_eval(sc.ctx, args)
    dcard("D.L1.a", meaning="re-saved with another meaning")
    with pytest.raises(SystemExit) as ex:
        sc.W.group_final_eval(sc.ctx, args)
    assert "changed after held-out; result stands for the earlier version" in str(ex.value) and "D.L1.a" in str(ex.value)
    dcard("D.L1.b")
    out = sc.W.group_final_eval(sc.ctx, args)
    assert calls == ["D.L1.a", "D.L1.b"]
    assert out["changed_after_held_out"] == [{"cand": "D.L1.a", "member": "red_x",
                                              "note": "changed after held-out; result stands for the earlier version"}]


# ---------------------------------------------------------------- Task 6: reporting and smaller fixes

class _StatRunner:
    """No rollouts: fixed stats for the original policy, the edit (stats with ops) and the random edits
    (many_edits)."""

    def __init__(self, pol, base, edited, randoms=None):
        self.base, self._b, self._e, self._r = pol, base, edited, randoms

    def stats(self, seeds, spec=None, ops=None):
        return dict(self._e if ops else self._b)

    def many_edits(self, seeds, edits):
        return [dict(self._r if self._r is not None else self._e) for _ in edits]


def _use_runner(sc, monkeypatch, runner):
    def fake_open(ctx, name, need=None, force=None):
        gd = B.group_dir(ctx["run"], name)
        return gd, B.load_group(gd), runner
    monkeypatch.setattr(sc.W, "open_group", fake_open)


def _two_members(sc, monkeypatch, neighbors=None):
    g = B.load_group(sc.gdir)
    g["members"].append({"name": "red_y", "metric": "land_dy_red", "change": "absolute", "goal_size": 0.03,
                         "targets": ["Rotation", "Pitch", "Elbow", "Wrist_Pitch"]})
    if neighbors:
        g["neighbors"] = neighbors
    B.write_yaml(sc.gdir / "group.yaml", g)
    monkeypatch.setattr(B, "ABSOLUTE", {"red_x", "red_y"})


def test_request_check_shows_checks(scratch):
    sc = scratch
    d = sc.gdir / "edits" / "e"
    d.mkdir(parents=True)
    B.write_yaml(d / "request.yaml", {"request": "x", "change": [{"member": "red_x", "direction": "increase",
                                                                  "size": 0.03}], "keep": []})
    out = sc.W.request_check(sc.ctx, SimpleNamespace(group="place", name="e", force_reason=None))
    assert "reach:red_x" in out["checks"] and "value" in out["checks"]["reach:red_x"]
    assert out["checks"]["change:red_x"]["ok"] is True
    assert out["reach_note"] == "reach is per member; reaching several members together is checked at plan-check"


def test_beats_random_per_member(scratch, monkeypatch):
    sc = scratch
    _two_members(sc, monkeypatch)
    base = {"mean_return": 1.0, "beh_red_x": 0.0, "beh_red_y": 0.0, "outcome_success": 1.0}
    edited = {**base, "beh_red_x": 0.05, "beh_red_y": -0.01}
    rand = {**base, "beh_red_x": 0.0, "beh_red_y": -0.02}
    _use_runner(sc, monkeypatch, _StatRunner(sc.runner.base, base, edited, rand))
    args = _edit(sc, [{"op": "shift", "layer": "L1", "card": "D.L1.y", "vector": {"n1": 0.1}, "amount": 1.0}],
                 ["D.L1.y"])
    d = sc.gdir / "edits" / "e"
    B.write_yaml(d / "request.yaml", {"request": "x", "keep": [],
                                      "change": [{"member": "red_x", "direction": "increase", "size": 0.03},
                                                 {"member": "red_y", "direction": "decrease", "size": 0.01}]})
    B.write_yaml(d / "plan.yaml", {"ops": B.read_yaml(d / "plan.yaml")["ops"], "cards": ["D.L1.y"],
                                   "prediction": {"red_x": 0.05, "red_y": -0.01}})
    out = sc.W.edit_check(sc.ctx, args)
    c = out["checks"]
    assert c["beats_random"]["ok"] and c["beats_random"]["value"]["edit"] == pytest.approx(0.05)
    assert "beats_random:red_x" not in c
    # per member (information): a random edit moved red_y further, but it did nothing for red_x
    assert c["beats_random:red_y"]["ok"] is True and c["beats_random:red_y"]["value"]["beaten_on_this_member"] is True
    assert c["beats_random:red_y"]["value"]["best_safe_random"] == pytest.approx(0.02)
    # joint: no single safe random edit is as good on every requested member
    assert c["beats_random:joint"]["ok"] is True and c["beats_random:joint"]["value"]["dominating_random_edits"] == 0
    assert "beats_random:red_y" not in out["failed"] and "beats_random:joint" not in out["failed"]


def test_beats_random_joint_fails_when_one_random_edit_does_the_whole_job(scratch, monkeypatch):
    sc = scratch
    _two_members(sc, monkeypatch)
    base = {"mean_return": 1.0, "beh_red_x": 0.0, "beh_red_y": 0.0, "outcome_success": 1.0}
    edited = {**base, "beh_red_x": 0.05, "beh_red_y": -0.01}
    rand = {**base, "beh_red_x": 0.06, "beh_red_y": -0.02}
    _use_runner(sc, monkeypatch, _StatRunner(sc.runner.base, base, edited, rand))
    args = _edit(sc, [{"op": "shift", "layer": "L1", "card": "D.L1.y", "vector": {"n1": 0.1}, "amount": 1.0}],
                 ["D.L1.y"])
    d = sc.gdir / "edits" / "e"
    B.write_yaml(d / "request.yaml", {"request": "x", "keep": [],
                                      "change": [{"member": "red_x", "direction": "increase", "size": 0.03},
                                                 {"member": "red_y", "direction": "decrease", "size": 0.01}]})
    B.write_yaml(d / "plan.yaml", {"ops": B.read_yaml(d / "plan.yaml")["ops"], "cards": ["D.L1.y"],
                                   "prediction": {"red_x": 0.05, "red_y": -0.01}})
    out = sc.W.edit_check(sc.ctx, args)
    c = out["checks"]
    assert c["beats_random:joint"]["ok"] is False and c["beats_random:joint"]["value"]["dominating_random_edits"] >= 1
    assert "beats_random:joint" in out["failed"]
    assert c["beats_random"]["ok"] is True          # per member: information only in a multi-member request


def test_goal_check_says_when_reach_was_never_recorded():
    from armedit.workflow import goal_check
    c = goal_check(0.01, "increase", 0.03, 0.15, None, recorded=False)
    assert "not recorded" in str(c["value"]["largest_safe_change"])
    c = goal_check(0.01, "increase", 0.03, 0.15, None)
    assert c["value"]["largest_safe_change"] == "none in the requested direction"


def test_safe_one_sided_neighbors():
    T = {"edit_return_frac": 0.9, "edit_max_outcome_rise": 0.05}
    st = {"mean_return": 1.0}
    tol = {"success": 0.1, "timeout": 0.05, "x": 0.01}
    sides = {"success": "no_decrease", "timeout": "no_increase"}
    assert B.safe(st, st, T, {"success": 0.111}, tol, neighbor_sides=sides)
    assert not B.safe(st, st, T, {"success": -0.111}, tol, neighbor_sides=sides)
    assert B.safe(st, st, T, {"timeout": -0.2}, tol, neighbor_sides=sides)
    assert not B.safe(st, st, T, {"timeout": 0.2}, tol, neighbor_sides=sides)
    assert not B.safe(st, st, T, {"x": -0.02}, tol, neighbor_sides=sides)       # not an outcome: both ways
    assert not B.safe(st, st, T, {"success": 0.111}, tol)                        # no sides given: as before


def test_dose_curve_success_rise_is_safe(scratch, monkeypatch):
    sc = scratch
    nbs = [{"name": "success", "metric": "return", "tolerance": 0.1},
           {"name": "timeout", "metric": "outcome: timeout", "change": "absolute", "tolerance": 0.05},
           {"name": "spread", "metric": "land_dx_red", "tolerance": 0.1}]
    _two_members(sc, monkeypatch, nbs)
    assert sc.W.neighbor_sides(B.load_group(sc.gdir)) == {"success": "no_decrease", "timeout": "no_increase"}
    base = {"mean_return": 0.9, "beh_red_x": 0.0, "beh_red_y": 0.0, "beh_success": 0.9, "beh_timeout": 0.1,
            "beh_spread": 1.0}
    _direction_card(sc)
    args = SimpleNamespace(group="place", cand="D.L1.x", op="shift", grid="0.5", gate=None, outputs=None,
                           force_reason=None, redefines=None)
    _use_runner(sc, monkeypatch, _StatRunner(sc.runner.base, base, {**base, "beh_success": 1.0, "mean_return": 1.0,
                                                                    "beh_timeout": 0.0}))
    out = sc.W.sensitivity(sc.ctx, args)
    assert out["curve"][0]["safe"] is True, out["curve"]
    _use_runner(sc, monkeypatch, _StatRunner(sc.runner.base, base, {**base, "beh_success": 0.8}))
    assert sc.W.sensitivity(sc.ctx, args)["curve"][0]["safe"] is False
    _use_runner(sc, monkeypatch, _StatRunner(sc.runner.base, base, {**base, "beh_timeout": 0.2}))
    assert sc.W.sensitivity(sc.ctx, args)["curve"][0]["safe"] is False
    _use_runner(sc, monkeypatch, _StatRunner(sc.runner.base, base, {**base, "beh_spread": 0.8}))
    assert sc.W.sensitivity(sc.ctx, args)["curve"][0]["safe"] is False


def test_probe_condition_variable(sort_task):
    from armedit import analysis, bank
    pol = sort_task.load_policy()
    tr, va = bank.load(SORT_RUN, "train")["obs"], bank.load(SORT_RUN, "val")["obs"]
    cond = "holding == 1 and grip_z < 0.1"
    res = analysis.probe(pol, tr, va, sort_task.variables, "L1", cond, n_random=2, min_r2=0.0)
    assert res["metric"] == "auc" and res["variable"] == cond
    with pytest.raises(ValueError, match="grip_to_left_bin"):        # the error lists the variables
        analysis.probe(pol, tr, va, sort_task.variables, "L1", "carry_red == 1 and no_such_var < 0.08", n_random=2)
    with pytest.raises(ValueError, match="no_such_var"):
        analysis.probe(pol, tr, va, sort_task.variables, "L1", "no_such_var", n_random=2)
    with pytest.raises(ValueError):
        analysis.probe(pol, tr, va, sort_task.variables, "L1", "holding == 1 and __import__('os')", n_random=2)


_FAKE_PROBE = {"layer": "L1", "used_beyond_random": True, "probe": 0.9, "metric": "auc", "best_single_neuron": "n0",
               "best_single_score": 0.5, "stored_as_direction": True, "remove_direction_score": 0.1,
               "remove_random_direction_score": 0.8, "null_kind": "random", "states": 10,
               "direction_spec": {"layer": "L1", "vector": [1.0, 0.0]},
               "shift_vector": {"layer": "L1", "vector_all": [0.2, 0.1], "r2": [0.95, 0.5], "vector": [0.2, 0.0]}}


def _fake_probe_ws(tmp_path, monkeypatch, fake):
    from armedit import analysis, bank
    from armedit.workspace import init_workspace
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    monkeypatch.setattr(analysis, "probe", lambda *a, **k: json.loads(json.dumps(fake)))
    monkeypatch.setattr(bank, "load", lambda *a, **k: {"obs": np.zeros((4, 23), dtype=np.float32)})
    return init_workspace(tmp_path / "ws", examples=False)


def test_probe_cmd_condition_and_unknown(sort_task, tmp_path, monkeypatch):
    from armedit.ops import run_op
    from armedit import analysis
    ws = _fake_probe_ws(tmp_path, monkeypatch, _FAKE_PROBE)
    a = run_op("probe", "so100/sort", ws, variable="carry_red == 1 and grip_to_left_bin < 0.08", layer="L1")
    b = run_op("probe", "so100/sort", ws, variable="carry_red == 1 and grip_to_left_bin > 0.08", layer="L1")
    assert Path(a["shift_vector_file"]).exists() and a["shift_vector_file"] != b["shift_vector_file"]
    plain = run_op("probe", "so100/sort", ws, variable="grip_x", layer="L1")
    assert Path(plain["shift_vector_file"]).name.startswith("shift-L1-grip_x-")
    monkeypatch.setattr(analysis, "probe", _REAL_PROBE)     # the real probe refuses before any work
    with pytest.raises(SystemExit, match="grip_to_left_bin"):
        run_op("probe", "so100/sort", ws, variable="carry_red == 1 and nope < 0.08", layer="L1")


def test_probe_hint_when_kept_part_moves_nothing(sort_task, tmp_path, monkeypatch):
    from armedit.ops import run_op
    fake = json.loads(json.dumps(_FAKE_PROBE))
    fake["shift_vector"]["vector"] = [0.0, 0.001]
    ws = _fake_probe_ws(tmp_path, monkeypatch, fake)
    out = run_op("probe", "so100/sort", ws, variable="grip_x", layer="L1")
    assert "--min-r2" in out["hint"] and out["kept_norm_frac"] < 0.1
    ws2 = _fake_probe_ws(tmp_path / "b", monkeypatch, _FAKE_PROBE)
    assert "hint" not in run_op("probe", "so100/sort", ws2, variable="grip_x", layer="L1")


def test_design_unit_reuse_checks_gate_scope(scratch):
    sc = scratch
    spec = {**_BLUE, "detector": {"terms": {"block_is_red": -1}, "bias": 0.5, "sharpness": 2, "gate": "holding"}}
    out = sc.W.design_unit(sc.ctx, SimpleNamespace(group="place", name="g", spec=json.dumps(spec),
                                                   intended="carry_blue == 1", member="red_x", meaning=None, save=False,
                                                   force_reason="test", reuse_scope=None))
    sets = out["existing_detectors_checked"]["sets"]
    gate_sets = [s for s in sets if s["scope"] == "holding == 1"]
    assert gate_sets and "gate" in gate_sets[0]["source"], sets


def test_final_eval_hash_covers_direction_file_contents(scratch, monkeypatch):
    sc = scratch
    calls, dcard, args = _final_eval_setup(sc, monkeypatch)
    f = _direction_card(sc, "D.L1.a")
    card = B.load_card(sc.gdir, "D.L1.a")
    card["mechanism"] = {"red_x": {"kind": "direction", "verified": True}}
    B.write_yaml(B.card_path(sc.gdir, "D.L1.a"), card)
    sc.W.group_final_eval(sc.ctx, args)
    v = np.zeros(256)
    v[1] = 0.05
    Path(f).write_text(json.dumps({"layer": "L1", "vector": v.tolist()}))      # re-probed, same path
    dcard("D.L1.b")
    out = sc.W.group_final_eval(sc.ctx, args)
    assert [x["cand"] for x in out.get("changed_after_held_out", [])] == ["D.L1.a"]


def test_malformed_condition_is_value_error():
    import pytest
    from armedit.conditions import check_condition
    for bad in ("holding == 1 and", "holding == 1 holding == 0"):
        with pytest.raises(ValueError):
            check_condition(bad, ["holding"])
    check_condition("holding == 1 and (holding == 0 or holding == 1)", ["holding"])
