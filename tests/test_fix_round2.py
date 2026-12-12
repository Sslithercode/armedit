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
    t35 = _typical(pol, bank.load(sc.tmp, "train")["obs"], 35)
    h = ca["value"]["n35"]
    assert h["component"] == pytest.approx(1.6) and h["effective_amount"] == pytest.approx(-0.1)
    assert h["typical_on_activity"] == pytest.approx(t35, rel=1e-3)          # stored rounded (B._plain)
    assert h["ratio"] == pytest.approx(1.6 * 0.1 / t35, rel=1e-3)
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
