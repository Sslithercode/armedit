"""Probe and sensitivity gaps (docs/superpowers/plans/2026-12-11-armedit-method-fixes.md, Task 2): keep-fixed
expressions, probe result files that don't overwrite each other, U-gated dose curves, reuse before adding.

    uv run python -m pytest tests/test_probe_tools.py -q
"""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from armedit import behavior as B

HERE = Path(__file__).resolve().parent
SORT_RUN = HERE / "fixtures" / "so100_sort_run"


@pytest.fixture
def sort_task(monkeypatch, tmp_path_factory):
    from armedit.task import Task
    cwd = tmp_path_factory.mktemp("sort_cwd")
    shutil.copytree(SORT_RUN, cwd / "runs" / "so100" / "sort")
    monkeypatch.chdir(cwd)
    return Task("so100/sort")


# ---------------------------------------------------------------- safe expressions

def test_expr_safe_and_rejects():
    from armedit.expressions import compile_expr
    names = ["a", "b", "c_rot", "q_rot"]
    obs = np.array([[1.0, 2.0, 0.5, 0.25], [3.0, -1.0, 1.0, 2.0]])
    assert np.allclose(compile_expr("c_rot-q_rot", names)(obs), [0.25, -1.0])
    assert np.allclose(compile_expr("-(a + 2) * b / 4", names)(obs), [-1.5, 1.25])
    assert np.allclose(compile_expr("a", names)(obs), [1.0, 3.0])
    assert np.allclose(compile_expr("2.5", names)(obs), [2.5, 2.5])
    # a dict of functions of obs (task variables)
    f = compile_expr("v - a", {"v": lambda o: o[:, 1] * 10, "a": lambda o: o[:, 0]})
    assert np.allclose(f(obs), [19.0, -13.0])
    for bad, part in [("__import__('os')", "__import__"), ("a.b", "a.b"), ("x[0]", "x[0]"), ("nope + a", "nope"),
                      ("os.system(1)", "os.system"), ("a ** 2", "a ** 2"), ("a < b", "a < b"), ("'s'", "'s'"),
                      ("lambda: 1", "lambda"), ("a +", "not valid")]:
        with pytest.raises(ValueError) as ex:
            compile_expr(bad, names)
        assert part in str(ex.value), (bad, str(ex.value))
    with pytest.raises(ValueError, match="c_rot"):          # unknown names: the closest known ones are listed
        compile_expr("c_rott - q_rot", names)
    for huge in ("-" * 100000 + "a", "(" * 5000 + "a" + ")" * 5000, "+".join(["a"] * 50000)):
        with pytest.raises(ValueError):
            compile_expr(huge, names)


# ---------------------------------------------------------------- probe keep_fixed

def test_probe_keep_fixed_expression(sort_task):
    from armedit import analysis, bank
    pol = sort_task.load_policy()
    tr, va = bank.load(SORT_RUN, "train")["obs"], bank.load(SORT_RUN, "val")["obs"]
    ic, iq = sort_task.inputs.index("c_rot"), sort_task.inputs.index("q_rot")
    res = analysis.probe(pol, tr, va, sort_task.variables, "input", "grip_x", n_random=3,
                         keep_fixed=["c_rot-q_rot"], inputs=sort_task.inputs)
    v = res["shift_vector"]["vector_all"]
    assert abs(v[ic] - v[iq]) <= 1e-6 * max(abs(v[ic]), abs(v[iq]), 1e-12)
    assert res["keep_fixed"] == ["c_rot-q_rot"] and res["shift_vector"]["keep_fixed"] == ["c_rot-q_rot"]
    plain = analysis.probe(pol, tr, va, sort_task.variables, "input", "grip_x", n_random=3)
    w = plain["shift_vector"]["vector_all"]
    assert abs(w[ic] - w[iq]) > 1e-3 * max(abs(w[ic]), abs(w[iq]))
    # a bad expression is refused, never evaluated
    with pytest.raises(ValueError, match="os.system"):
        analysis.probe(pol, tr, va, sort_task.variables, "input", "grip_x", n_random=3,
                       keep_fixed=["os.system(1)"], inputs=sort_task.inputs)


# ---------------------------------------------------------------- cmd_probe result files

_FAKE = {"layer": "L1", "used_beyond_random": True, "probe": 0.9, "metric": "r2", "best_single_neuron": "n0",
         "best_single_score": 0.5, "stored_as_direction": True, "remove_direction_score": 0.1,
         "remove_random_direction_score": 0.8, "null_kind": "random", "states": 10,
         "direction_spec": {"layer": "L1", "vector": [1.0, 0.0]},
         "shift_vector": {"layer": "L1", "vector_all": [0.2, 0.1], "r2": [0.95, 0.5], "vector": [0.2, 0.0]}}


@pytest.fixture
def fake_probe(monkeypatch, tmp_path):
    from armedit import analysis, bank
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    seen = []

    def fake(*a, **k):
        seen.append(k)
        return json.loads(json.dumps(_FAKE))
    monkeypatch.setattr(analysis, "probe", fake)
    monkeypatch.setattr(bank, "load", lambda *a, **k: {"obs": np.zeros((4, 23), dtype=np.float32)})
    monkeypatch.chdir(tmp_path)
    return seen


def test_probe_results_not_overwritten(tmp_path, fake_probe):
    from armedit.ops import run_op
    from armedit.workspace import init_workspace
    ws = init_workspace(tmp_path / "ws", examples=False)
    a = run_op("probe", "so100/sort", ws, variable="red_x", layer="L1")
    b = run_op("probe", "so100/sort", ws, variable="red_x", layer="L1", scope="holding == 1")
    c = run_op("probe", "so100/sort", ws, variable="red_x", layer="L1", keep_fixed="c_rot-q_rot")
    files = {x["shift_vector_file"] for x in (a, b, c)}
    assert len(files) == 3 and all(Path(f).exists() for f in files)
    for f in files:
        name = Path(f).name
        assert name.startswith("shift-L1-red_x-") and len(name) == len("shift-L1-red_x-") + 8 + len(".json")
    assert len({x["direction_spec_file"] for x in (a, b, c)}) == 3
    # the same settings -> the same file (re-running replaces its own result only)
    assert run_op("probe", "so100/sort", ws, variable="red_x", layer="L1")["shift_vector_file"] == a["shift_vector_file"]
    assert fake_probe[2]["keep_fixed"] == ["c_rot-q_rot"]


def test_probe_refuses_bad_keep_fixed(tmp_path, fake_probe):
    from armedit.ops import run_op
    from armedit.workspace import init_workspace
    ws = init_workspace(tmp_path / "ws", examples=False)
    with pytest.raises(SystemExit, match="os.system"):
        run_op("probe", "so100/sort", ws, variable="red_x", layer="L1", keep_fixed="os.system(1)")


def test_probe_save_reports_files(tmp_path, fake_probe):
    import yaml
    from armedit.ops import run_op
    from armedit.workspace import init_workspace
    ws = init_workspace(tmp_path / "ws", examples=False)
    out = run_op("probe", "so100/sort", ws, variable="red_x", layer="L1", group="placement", member="m",
                 cand="D.L1.test_x", save=True, keep_fixed="c_rot-q_rot")
    assert out["saved"] == {"card": "D.L1.test_x",
                            "direction_file": "runs/so100/sort/groups/placement/directions/D.L1.test_x.json"}
    card = yaml.safe_load(Path(out["saved_card"]).read_text())
    assert card["keep_fixed"] == ["c_rot-q_rot"]


# ---------------------------------------------------------------- design-unit: reuse before adding

def _scratch_run(tmp_path, sort_task, member_scope=None):
    from armedit.checks import thresholds
    (tmp_path / "bank").mkdir()
    for f in ("train.npz", "val.npz"):
        shutil.copy(SORT_RUN / "bank" / f, tmp_path / "bank" / f)
    gdir = B.group_dir(tmp_path, "place")
    m = {"name": "red_x", "metric": "land_dx_red", "change": "absolute", "goal_size": 0.03,
         "targets": ["Rotation", "Pitch", "Elbow", "Wrist_Pitch"]}
    if member_scope:
        m["scope"] = member_scope
    B.write_yaml(gdir / "group.yaml", {"name": "place", "goal_size": 0.03, "members": [m]})
    B.record(gdir, "1_group", True, {}, "localize")
    return gdir, {"task": sort_task, "run": tmp_path, "T": thresholds(tmp_path), "argv": []}


_RED = {"layer": "L1", "detector": {"terms": {"holding": 1, "block_is_red": 1}, "bias": -1.5, "sharpness": 2},
        "action": {"shift": {"vector": {"n0": 0.1}}}, "amount": 1.0}
_BLUE = {"layer": "L1", "detector": {"terms": {"holding": 1, "block_is_red": -1}, "bias": -0.5, "sharpness": 2},
         "action": {"shift": {"vector": {"n0": 0.1}}}, "amount": 1.0}


def _du_args(name, spec, intended, **kw):
    return SimpleNamespace(**{"group": "place", "name": name, "spec": json.dumps(spec), "intended": intended,
                              "member": None, "meaning": None, "save": True, "force_reason": None,
                              "reuse_scope": None, **kw})


def test_design_unit_refuses_when_existing_detector(tmp_path, sort_task):
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task)
    with pytest.raises(SystemExit) as ex:
        W.design_unit(ctx, _du_args("cr", _RED, "carry_red == 1"))
    msg = str(ex.value)
    assert "n198 already detects carry_red == 1 (AUC 0.99" in msg and "--gate n198" in msg and "--force-reason" in msg
    assert B.load_card(gdir, "U.cr") is None
    forced = _du_args("cr", _RED, "carry_red == 1")
    forced.force_reason = "need a new one"
    out = W.design_unit(ctx, forced)
    chk = out["existing_detectors_checked"]
    assert chk["best"]["unit"] == "n198" and chk["best"]["auc"] >= 0.95 and chk["forced"] == "need a new one"
    assert B.load_card(gdir, "U.cr")["existing_detectors_checked"]["best"]["unit"] == "n198"
    log = (gdir / "decisions.md").read_text(encoding="utf-8")
    assert "U.cr" in log and "n198" in log and "need a new one" in log and "reuse-before-adding" in log


def test_design_unit_refuses_scoped_detector(tmp_path, sort_task):
    """carry_blue: no L1 unit reaches 0.95 over the whole bank, but n35 does among holding states (fires on)."""
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task)
    with pytest.raises(SystemExit) as ex:
        W.design_unit(ctx, _du_args("cb", _BLUE, "carry_blue == 1", reuse_scope="holding == 1"))
    msg = str(ex.value)
    assert "n35 already detects carry_blue == 1 within holding == 1 (AUC 0.96" in msg and "--gate n35" in msg
    assert "n198" not in json.loads(msg)["reason"]          # n198 is off where carry_blue holds: no gate advice


def test_design_unit_checks_member_scopes(tmp_path, sort_task):
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task, member_scope="holding == 1")
    with pytest.raises(SystemExit, match="n35 already detects carry_blue == 1 within holding == 1"):
        W.design_unit(ctx, _du_args("cb", _BLUE, "carry_blue == 1"))


def test_design_unit_anti_detector_not_refused(tmp_path, sort_task):
    """carry_red == 0: n198 detects it only by being OFF (AUC 0.995 as max(a, 1-a)); a gate can't invert it."""
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task)
    spec = {**_RED, "detector": {"terms": {"holding": -1}, "bias": 0.5, "sharpness": 2}}
    out = W.design_unit(ctx, _du_args("nr", spec, "carry_red == 0"))
    chk = out["existing_detectors_checked"]
    assert chk["existing"] == [] and chk["best"]["auc"] < 0.95
    assert any(a["unit"] == "n198" and a["auc"] >= 0.95 for a in chk["anti_detectors"])
    assert all("gate" not in json.dumps(a) for a in chk["anti_detectors"])


def test_design_unit_records_check_when_none_exists(tmp_path, sort_task):
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task)
    cond = "block_y > -0.25 and block_y < -0.23"
    out = W.design_unit(ctx, _du_args("band", _BLUE, cond))
    chk = out["existing_detectors_checked"]
    assert chk["threshold"] == 0.95 and chk["best"]["auc"] < 0.9 and chk["existing"] == [] and "forced" not in chk
    assert [x["scope"] for x in chk["sets"]] == [None]
    assert B.load_card(gdir, "U.band")["existing_detectors_checked"] == chk
    assert not (gdir / "decisions.md").exists()


def test_design_unit_check_skipped_when_not_boolean(tmp_path, sort_task):
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task)
    out = W.design_unit(ctx, _du_args("cb", _BLUE, "grip_x * 0 > 1"))      # never true: nothing to compare
    assert out["existing_detectors_checked"]["sets"][0]["skipped"]


# ---------------------------------------------------------------- sensitivity --gate U.<name>

def _direction_card(gdir, tmp_path, n=256):
    v = np.zeros(n)
    v[0] = 0.05
    f = tmp_path / "dir.json"
    f.write_text(json.dumps({"layer": "L1", "vector": v.tolist()}))
    B.write_yaml(B.card_path(gdir, "D.L1.x"), {"id": "D.L1.x", "kind": "direction", "direction_layer": "L1",
                                               "layer": "L1", "variable": "grip_x", "direction_file": str(f)})


def _sens_args(gate, grid="0,1"):
    return SimpleNamespace(group="place", cand="D.L1.x", op="shift", grid=grid, gate=gate, outputs=None,
                           force_reason=None, redefines=None)


def test_sensitivity_gate_new_unit(tmp_path, sort_task):
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task)
    W.design_unit(ctx, _du_args("x", _BLUE, "carry_blue == 1"))
    _direction_card(gdir, tmp_path)
    out = W.sensitivity(ctx, _sens_args("U.x"))
    assert out["gate"] == "U.x" and out["gate_unit"]["card"] == "U.x" and out["gate_norm"] > 0
    assert "plan-check additivity and edit-check" in out["gate_unit"]["note"]
    sens = B.load_card(gdir, "D.L1.x")["sensitivity"]
    assert sens["gate"] == "U.x"
    row = next(x for x in sens["curve"] if x["value"] == 1.0)
    kinds = [o["op"] for o in row["ops"]]
    assert kinds == ["add_unit", "shift"] and row["ops"][-1]["gate"] == "U.x" and row["ops"][0]["name"] == "x"
    zero = next(x for x in sens["curve"] if x["value"] == 0.0)
    assert zero["safe"] and abs(zero["return_frac"] - 1.0) < 1e-9


def test_sensitivity_gate_unknown_lists_cards(tmp_path, sort_task):
    from armedit import workflow as W
    gdir, ctx = _scratch_run(tmp_path, sort_task)
    W.design_unit(ctx, _du_args("x", _BLUE, "carry_blue == 1"))
    _direction_card(gdir, tmp_path)
    with pytest.raises(SystemExit) as ex:
        W.sensitivity(ctx, _sens_args("U.nope"))
    assert "U.nope" in str(ex.value) and "U.x" in str(ex.value)
