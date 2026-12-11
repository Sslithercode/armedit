"""Tests for the edit ops, interventions, card handling and cache keys.

    uv run python -m pytest tests/test_core.py -q

Uses a small random MLP and the SO-100 sorting adapter (no rollouts), so it runs in seconds.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

HERE = Path(__file__).resolve().parent

from armedit import behavior as B
from armedit import edit
from armedit.analysis import forward
from armedit.policy import MLPPolicy


@pytest.fixture
def pol():
    torch.manual_seed(0)
    return MLPPolicy([8, 32, 16, 2], "relu", "tanh").eval()


@pytest.fixture
def obs():
    rng = np.random.default_rng(0)
    o = rng.standard_normal((200, 8)).astype(np.float32)
    o[:, 6] = (o[:, 6] > 0).astype(np.float32)          # a 0/1 input to gate on
    return o


def test_ungated_input_shift_equals_shifted_observation(pol, obs):
    v = np.random.default_rng(1).standard_normal(8) * 0.1
    e, _ = edit.apply(pol, [{"op": "shift", "layer": "input", "vector": v.tolist(), "amount": 2.0}])
    assert np.abs(forward(e, obs)[2] - forward(pol, obs + 2 * v)[2]).max() < 1e-5


def test_gated_shift_edit_equals_gated_intervention(pol, obs):
    v = np.random.default_rng(2).standard_normal(16) * 0.3
    for layer, gate, vec in (("input", 6, np.random.default_rng(3).standard_normal(8) * 0.1), ("L1", 5, None)):
        if vec is None:
            vec = np.random.default_rng(4).standard_normal(32) * 0.3
        op = {"op": "shift", "layer": layer, "vector": vec.tolist(), "amount": 1.5, "gate": gate}
        e, _ = edit.apply(pol, [op])
        spec = [{"layer": layer, "op": "shift", "vector": vec.tolist(), "amount": 1.5, "gate": gate}]
        assert np.abs(forward(e, obs)[2] - forward(pol, obs, spec)[2]).max() < 1e-5, layer
    assert v is not None


def test_every_op_undoes_exactly(pol):
    ops = [{"op": "bias", "layer": "L2", "unit": 3, "delta": 0.4},
           {"op": "scale_out", "layer": "L2", "unit": 1, "output": 0, "scale": 0.5},
           {"op": "scale_unit", "layer": "L1", "unit": 2, "scale": 1.3},
           {"op": "shift", "layer": "input", "vector": {"6": 0.0, "0": 0.2}, "gate": 6},
           {"op": "shift", "layer": "L1", "vector": list(np.ones(32) * 0.01), "amount": -1}]
    e, log = edit.apply(pol, ops)
    assert not edit.identical(e, pol)
    assert edit.identical(edit.undo(e, log), pol)


def test_shift_vector_from_file(pol, tmp_path):
    f = tmp_path / "d.json"
    f.write_text('{"layer": "L1", "vector": ' + str([0.01] * 32) + "}")
    a, _ = edit.apply(pol, [{"op": "shift", "layer": "L1", "vector": {"file": str(f)}}])
    b, _ = edit.apply(pol, [{"op": "shift", "layer": "L1", "vector": [0.01] * 32}])
    assert edit.identical(a, b)


def test_subsets_keeps_direction_cards(tmp_path):
    gdir = B.group_dir(tmp_path, "g")
    B.write_yaml(B.card_path(gdir, "L2.n5"), {"id": "L2.n5", "kind": "single"})
    B.write_yaml(B.card_path(gdir, "L2.n9"), {"id": "L2.n9", "kind": "single"})
    B.write_yaml(B.card_path(gdir, "D.L1.x"), {"id": "D.L1.x", "kind": "direction"})
    retired = B.retire_orphan_cards(gdir, {"L2.n5"})
    assert retired == ["L2.n9"]
    assert {c["id"] for c in B.cards(gdir)} == {"L2.n5", "D.L1.x"}


def test_keep_best_never_replaces_a_better_rule():
    good = {"fires_when": "a", "verified": True, "checks": {"passed": True, "failed": [], "activation": {"mcc": 0.8}}}
    bad = {"fires_when": "b", "verified": False, "checks": {"passed": False, "failed": ["activation_mcc"], "activation": {"mcc": 0.3}}}
    kept, took = B.keep_best(good, bad)
    assert not took and kept["fires_when"] == "a" and [x["fires_when"] for x in kept["attempts"]] == ["b"]
    kept, took = B.keep_best(good, bad, replace=True)
    assert took and kept["fires_when"] == "b"


_CLASSIC_ADAPTER = """
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
from so100_sort import ACTIONS as _ACTIONS, OBS_NAMES, So100SortEnv
from armedit.registry import get_task
NAME = "so100_sort"
DESCRIPTION = "d"
ACTIONS = list(_ACTIONS)
VARIABLES = {}
def make_env():
    return So100SortEnv()
def load_policy():
    return get_task("so100/sort").load_default_policy()
"""

# a project environment module the classic adapter imports (as the old arm/so100_sort.py did)
_CLASSIC_ENV = """
from armedit.robots.so100 import PROFILE
from armedit.tasks.so100.sort import OBS_NAMES, SortEnv
ACTIONS = list(PROFILE.sim_joints)
So100SortEnv = SortEnv
"""


def test_cache_key_changes_with_adapter_and_env_code(tmp_path):
    """The SO-100 adapter and its environment module, copied into a scratch project: editing either one
    changes the cache key."""
    from armedit.rollouts import code_hash
    from armedit.task import Task
    (tmp_path / "tasks").mkdir()
    (tmp_path / "lib").mkdir()
    dst = tmp_path / "tasks" / "so100_sort.py"
    env = tmp_path / "lib" / "so100_sort.py"
    env.write_text(_CLASSIC_ENV, encoding="utf-8")
    # a classic adapter that imports a project module
    text = _CLASSIC_ADAPTER
    dst.write_text(text, encoding="utf-8")
    saved = sys.modules.pop("so100_sort", None)      # import the scratch copy of the environment
    try:
        h1 = code_hash(Task(dst))
        dst.write_text(text + "\n# a metric changed\n", encoding="utf-8")
        h2 = code_hash(Task(dst))
        env.write_text(env.read_text(encoding="utf-8") + "\n# the environment changed\n", encoding="utf-8")
        h3 = code_hash(Task(dst))
    finally:
        sys.modules.pop("so100_sort", None)
        if saved is not None:
            sys.modules["so100_sort"] = saved
    assert h1 != h2 and h2 != h3


def test_absolute_effects():
    B.ABSOLUTE = {"release_x"}
    try:
        e = B.effects({"beh_release_x": 0.001, "beh_effort": 2.0, "mean_return": 1.0},
                      {"beh_release_x": 0.031, "beh_effort": 1.0, "mean_return": 1.0}, ["release_x", "effort"])
        assert abs(e["release_x"] - 0.03) < 1e-12 and abs(e["effort"] + 0.5) < 1e-12
    finally:
        B.ABSOLUTE = set()


# ---------------------------------------------------------------- gate_norm

def test_gate_norm_edit_equals_intervention_and_scales_amount(pol, obs):
    vec = np.random.default_rng(5).standard_normal(32) * 0.3
    for layer, gate, v in (("input", 6, np.random.default_rng(6).standard_normal(8) * 0.1), ("L1", 5, vec)):
        op = {"op": "shift", "layer": layer, "vector": v.tolist(), "amount": 1.5, "gate": gate, "gate_norm": 2.5}
        e, _ = edit.apply(pol, [op])
        spec = [{"layer": layer, "op": "shift", "vector": v.tolist(), "amount": 1.5, "gate": gate, "gate_norm": 2.5}]
        assert np.abs(forward(e, obs)[2] - forward(pol, obs, spec)[2]).max() < 1e-5, layer
        # amount / g: the same edit as amount 0.6 without a gate_norm
        plain, _ = edit.apply(pol, [{**op, "amount": 1.5 / 2.5, "gate_norm": None}])
        assert np.abs(forward(e, obs)[2] - forward(plain, obs)[2]).max() < 1e-5, layer
    with pytest.raises(ValueError):
        edit.apply(pol, [{"op": "shift", "layer": "L1", "vector": vec.tolist(), "gate": 5, "gate_norm": 0}])


def test_undo_with_gate_norm(pol):
    ops = [{"op": "shift", "layer": "L1", "vector": list(np.ones(32) * 0.05), "amount": -0.7, "gate": 3, "gate_norm": 0.4},
           {"op": "shift", "layer": "input", "vector": {"0": 0.3}, "amount": 2.0, "gate": 6, "gate_norm": 1.0}]
    e, log = edit.apply(pol, ops)
    assert not edit.identical(e, pol)
    assert edit.identical(edit.undo(e, log), pol)


# ---------------------------------------------------------------- point metric forms

class _FakeTask:
    actions = ["left", "right"]
    variables = {"x": (lambda o: o[:, 0], "continuous"), "flag": (lambda o: o[:, 1], "binary")}
    metrics = {}


def test_point_metric_forms():
    states = np.array([[1.0, 0], [2.0, 1], [3.0, 1], [4.0, 0]], np.float32)
    actions = np.array([0, 1, 1, 0])
    final = np.array([9.0, 0], np.float32)
    behs = [{"name": "f", "metric": "first: x + a_right", "scope": "flag == 1"},
            {"name": "l", "metric": "last: x * 10", "scope": "flag == 1"},
            {"name": "end", "metric": "final: x - 1", "scope": "flag == 1"},
            {"name": "never", "metric": "first: x", "scope": "x > 100"},
            {"name": "s", "metric": "step: x", "scope": "flag == 1"}]
    out = B.compute_behaviors(_FakeTask, states, actions, True, behs, 1.0, 4, "ok", final_state=final)
    assert out["beh_f"] == 3.0            # x=2 on the first in-scope step, a_right=1
    assert out["beh_l"] == 30.0           # x=3 on the last in-scope step
    assert out["beh_end"] == 8.0          # after the last step
    assert np.isnan(out["beh_never"])
    assert out["beh_s"] == 2.5
    assert B.is_point_metric("final: x") and B.is_point_metric(" last: x") and not B.is_point_metric("step: x")
    assert np.isnan(B.compute_behaviors(_FakeTask, states, actions, True, behs[2:3], 1.0, 4, "ok")["beh_end"])


# ---------------------------------------------------------------- weak checks

def test_weak_check_marking():
    checks = {"a": B.chk_weak(1, "x", False, "only 2 safe random edits"),
              "b": B.chk_weak(1, "x", False),
              "c": B.chk_weak(1, "x", True, None),
              "d": B.chk(0, "y", True)}
    assert checks["a"]["ok"] is True and checks["a"]["weak"] is True and "2 safe" in checks["a"]["weak_reason"]
    assert checks["b"]["ok"] is False and "weak" not in checks["b"]
    assert B.weak_checks(checks) == ["a"]


# ---------------------------------------------------------------- calibration helpers

def test_null_margin_rule():
    from armedit.workflow import beats_null
    assert beats_null(-0.25, 0.1, 2.0, 0.02)
    assert not beats_null(0.15, 0.1, 2.0, 0.02)      # beats p90, but not 2 x p90
    assert beats_null(0.15, 0.1, 1.0, 0.02)
    assert not beats_null(0.01, 0.001, 2.0, 0.02)    # below min_effect
    assert not beats_null(float("nan"), 0.1, 2.0, 0.0)


def test_goal_tolerance():
    from armedit.workflow import goal_met
    assert goal_met(0.026, "increase", 0.03, 0.15)       # 0.0255 needed
    assert not goal_met(0.025, "increase", 0.03, 0.15)
    assert goal_met(-0.0256, "decrease", 0.03, 0.15)
    assert not goal_met(0.03, "decrease", 0.03, 0.15)


def test_additivity_direction():
    from armedit.workflow import additivity
    ok, rec, _ = additivity(-0.30, -0.20, "decrease", 0.3)   # overshoots in the requested direction
    assert ok and rec
    ok, rec, _ = additivity(-0.12, -0.20, "decrease", 0.3)   # 40% short
    assert not ok and rec
    ok, rec, _ = additivity(-0.16, -0.20, "decrease", 0.3)   # 20% short: fine, prediction kept
    assert ok and not rec
    ok, _, _ = additivity(0.05, -0.20, "decrease", 0.3)      # opposite sign
    assert not ok
    ok, _, _ = additivity(0.5, 0.2, "increase", 0.3)
    assert ok


def test_input_layer_probe_null_is_single_dims(pol, obs):
    from armedit.analysis import probe
    variables = {"x0": (lambda o: o[:, 0], "continuous")}
    res = probe(pol, obs[:150], obs[150:], variables, "input", "x0", n_random=5)
    assert res["null_kind"] == "single_input_dims" and res["n_random"] == 8
    res = probe(pol, obs[:150], obs[150:], variables, "L1", "x0", n_random=5)
    assert res["null_kind"] == "random_dense_directions" and res["n_random"] == 5


# ---------------------------------------------------------------- add_unit (a new neuron)

def _tail(pol, layer_idx, A):
    """The network's raw output from a hidden layer's activity (layer_idx 0 = L1)."""
    x = torch.as_tensor(A, dtype=torch.float32)
    for lin in pol.layers[layer_idx + 1:-1]:
        x = torch.relu(lin(x))
    return pol.layers[-1](x).detach().numpy()


def _shift_op(vec, amount=1.5, **det):
    return {"op": "add_unit", "layer": "L1", "name": "u",
            "detector": {"terms": {"0": 1.0}, "bias": -0.2, "shape": "step", "sharpness": 5.0, **det},
            "action": {"shift": {"vector": list(vec)}}, "amount": amount}


def test_add_unit_step_activity_and_silent_states_unchanged(pol, obs):
    vec = np.random.default_rng(7).standard_normal(32) * 0.3
    e, _ = edit.apply(pol, [_shift_op(vec)])
    raw1, acts, _ = forward(e, obs)
    s = edit.unit_activity(e, acts, "U.u")
    z = obs[:, 0] - 0.2
    assert np.abs(s - np.clip(5 * z, 0, 1)).max() < 1e-5
    assert e.layers[0].out_features == 34 and e.layers[1].in_features == 34
    raw0 = forward(pol, obs)[0]
    off = z <= 0
    assert off.any() and np.abs(raw1[off] - raw0[off]).max() < 1e-6
    assert np.abs(raw1[~off] - raw0[~off]).max() > 1e-3          # and it does something where it is on


def test_add_unit_ramp(pol, obs):
    op = _shift_op(np.zeros(32))
    op["detector"] = {"terms": {"0": 1.0, "1": 0.5}, "bias": -0.1, "shape": "ramp"}
    e, _ = edit.apply(pol, [op])
    _, acts, _ = forward(e, obs)
    assert e.layers[0].out_features == 33
    s = edit.unit_activity(e, acts, "u")
    assert np.abs(s - np.maximum(0, obs[:, 0] + 0.5 * obs[:, 1] - 0.1)).max() < 1e-5


def test_add_unit_gate_silences_it(pol, obs):
    e, _ = edit.apply(pol, [_shift_op(np.zeros(32), gate="6")])
    _, acts, _ = forward(e, obs)
    s = edit.unit_activity(e, acts, "U.u")
    g = obs[:, 6] == 1
    assert np.all(s[~g] == 0)
    # where the gate is 1, k*M*gate and k*(b - M) cancel in float32: s is exact to ~1e-7 * k * M
    assert np.abs(s[g] - np.clip(5 * (obs[g, 0] - 0.2), 0, 1)).max() < 2e-3


def test_add_unit_push_adds_to_raw_outputs(pol, obs):
    op = {"op": "add_unit", "layer": "L2", "name": "p",
          "detector": {"terms": {"n3": 1.0, "n5": -0.5}, "bias": 0.1, "sharpness": 2.0},
          "action": {"push": {"0": 0.5, "1": -0.3}}, "amount": 2.0}
    e, _ = edit.apply(pol, [op])
    raw1, acts1, _ = forward(e, obs)
    raw0, acts0, _ = forward(pol, obs)
    s = np.clip(2 * (acts0["L1"][:, 3] - 0.5 * acts0["L1"][:, 5] + 0.1), 0, 1)     # the detector reads L1
    assert np.abs(edit.unit_activity(e, acts1, "p") - s).max() < 1e-5
    assert np.abs(raw1 - (raw0 + 2.0 * s[:, None] * np.array([0.5, -0.3]))).max() < 1e-5
    with pytest.raises(ValueError):           # a push needs the last hidden layer
        edit.apply(pol, [{**op, "layer": "L1", "detector": {"terms": {"0": 1.0}, "sharpness": 1.0}}])


def test_add_unit_shift_equals_gated_shift_with_s_as_gate(pol, obs):
    vec = np.random.default_rng(8).standard_normal(32) * 0.3
    e, _ = edit.apply(pol, [_shift_op(vec, amount=1.5)])
    raw1 = forward(e, obs)[0]
    _, acts0, _ = forward(pol, obs)
    s = np.clip(5 * (obs[:, 0] - 0.2), 0, 1)
    expect = _tail(pol, 0, acts0["L1"] + 1.5 * s[:, None] * vec[None, :])
    assert np.abs(raw1 - expect).max() < 1e-5
    with pytest.raises(ValueError, match="direction of L1"):      # an input-layer vector on an L1 unit
        edit.apply(pol, [_shift_op(np.ones(8))])


def test_add_unit_and_of_two_l1_units(pol, obs):
    a = {"op": "add_unit", "layer": "L1", "name": "a", "detector": {"terms": {"0": 1.0}, "sharpness": 50.0},
         "action": {"shift": {"vector": [0.0] * 32}}, "amount": 0.0}
    b = {"op": "add_unit", "layer": "L1", "name": "b", "detector": {"terms": {}, "bias": 1.0, "sharpness": 1.0, "gate": "6"},
         "action": {"shift": {"vector": [0.0] * 32}}, "amount": 0.0}
    ab = {"op": "add_unit", "layer": "L2", "name": "ab",
          "detector": {"terms": {"U.a": 1.0, "U.b": 1.0}, "bias": -1.5, "sharpness": 10.0},
          "action": {"push": {"0": 1.0}}, "amount": 0.5}
    e, log = edit.apply(pol, [a, b, ab])
    raw1, acts, _ = forward(e, obs)
    sa, sb, sab = (edit.unit_activity(e, acts, n) for n in ("a", "b", "ab"))
    assert set(np.unique(sb)) <= {0.0, 1.0}
    clear = (sa == 0) | (sa == 1)
    want = (obs[:, 0] > 0) & (obs[:, 6] == 1)
    assert clear.mean() > 0.8
    assert np.array_equal(sab[clear] > 0.5, want[clear]) and np.all((sab[clear] == 0) | (sab[clear] == 1))
    raw0 = forward(pol, obs)[0]
    assert np.abs(raw1 - (raw0 + 0.5 * sab[:, None] * np.array([1.0, 0.0]))).max() < 1e-5
    assert edit.identical(edit.undo(e, log), pol)


def test_add_unit_undo_exact_with_other_ops(pol, obs):
    ops = [_shift_op(np.random.default_rng(9).standard_normal(32) * 0.2, gate="6"),
           {"op": "scale_unit", "layer": "L1", "unit": 2, "scale": 1.3},
           {"op": "shift", "layer": "L1", "vector": list(np.ones(32) * 0.01), "amount": -1},    # padded over the new units
           {"op": "add_unit", "layer": "L2", "name": "p", "detector": {"terms": {"U.u": 1.0}, "shape": "ramp"},
            "action": {"push": {"1": 0.4}}, "amount": 1.0},
           {"op": "bias", "layer": "L2", "unit": 3, "delta": 0.4}]
    e, log = edit.apply(pol, ops)
    assert not edit.identical(e, pol)
    assert tuple(e.layers[1].weight.shape) == (17, 34)
    r = edit.undo(e, log)
    assert edit.identical(r, pol) and tuple(r.layers[1].weight.shape) == (16, 32) and r.added_units == {}
    assert np.array_equal(forward(r, obs)[0], forward(pol, obs)[0])


def test_add_unit_save_load_roundtrip(pol, obs, tmp_path):
    import json as _json
    from armedit.policy import load_torch, save_torch
    from armedit.task import policy_hash
    e, log = edit.apply(pol, [_shift_op(np.ones(32) * 0.1)])
    save_torch(e, tmp_path / "p.pt")
    loaded = load_torch(tmp_path / "p.pt")
    assert edit.identical(loaded, e) and loaded.added_units == e.added_units
    assert np.array_equal(forward(loaded, obs)[0], forward(e, obs)[0])
    assert policy_hash(loaded) == policy_hash(e) != policy_hash(pol)
    log = _json.loads(_json.dumps(log))                   # as stored in edit_log.json
    assert edit.identical(edit.undo(loaded, log), pol)


class _NamedTask:
    inputs = ["x0", "x1", "x2", "x3", "x4", "x5", "holding", "x7"]
    actions = ["left", "right"]


def test_add_unit_name_resolution(tmp_path):
    from armedit.workflow import resolve_ops, resolve_spec
    ops = resolve_ops(_NamedTask, [
        {"op": "add_unit", "layer": "L1", "name": "a",
         "detector": {"terms": {"x0": 1, "n2": 0.5}, "gate": "holding", "sharpness": 3},
         "action": {"shift": {"vector": {"n4": 0.5, "7": 1}}}, "amount": 2},
        {"op": "add_unit", "layer": "L2", "name": "p", "detector": {"terms": {"U.a": 1.0, "n3": -1}, "gate": "U.a"},
         "action": {"push": {"right": 0.5, "0": 1}}}])
    assert ops[0]["detector"]["terms"] == {"0": 1.0, "2": 0.5} and ops[0]["detector"]["gate"] == "6"
    assert ops[0]["action"]["shift"]["vector"] == {"4": 0.5, "7": 1.0} and ops[0]["amount"] == 2.0
    assert ops[1]["detector"]["terms"] == {"U.a": 1.0, "3": -1.0} and ops[1]["detector"]["gate"] == "U.a"
    assert ops[1]["action"]["push"] == {"1": 0.5, "0": 1.0} and ops[1]["amount"] == 1.0
    assert resolve_spec(_NamedTask, None, [{"op": "add_unit", **{k: v for k, v in ops[0].items() if k != "op"}}])[0] == ops[0]
    f = tmp_path / "d.json"
    f.write_text('{"layer": "input", "vector": [0.1, 0, 0, 0, 0, 0, 0, 0]}')
    with pytest.raises(SystemExit, match="OWN layer"):
        resolve_ops(_NamedTask, [{"op": "add_unit", "layer": "L1", "name": "a", "detector": {"terms": {"x0": 1}},
                                  "action": {"shift": {"vector": {"file": str(f)}}}}])
    with pytest.raises(SystemExit):
        resolve_ops(_NamedTask, [{"op": "add_unit", "layer": "L2", "name": "p", "detector": {"terms": {"n1": 1}},
                                  "action": {"push": {"up": 1}}}])


def test_subsets_keeps_new_unit_cards(tmp_path):
    gdir = B.group_dir(tmp_path, "g")
    B.write_yaml(B.card_path(gdir, "L2.n9"), {"id": "L2.n9", "kind": "single"})
    B.write_yaml(B.card_path(gdir, "U.lift"), {"id": "U.lift", "kind": "new_unit"})
    assert B.retire_orphan_cards(gdir, set()) == ["L2.n9"]
    assert {c["id"] for c in B.cards(gdir)} == {"U.lift"}


# ---------------------------------------------------------------- absolute behaviors: min_effect and keep tolerance

_T = {"localize_min_effect": 0.02, "absolute_min_effect_frac": 0.25, "neighbor_tol": 0.1}
_G = {"name": "g", "goal_size": 0.04,
      "members": [{"name": "px", "metric": "final: x", "change": "absolute", "goal_size": 0.01},
                  {"name": "py", "metric": "final: y", "change": "absolute"},
                  {"name": "pz", "metric": "final: z", "change": "absolute", "goal_size": 0.01, "min_effect": 0.005},
                  {"name": "effort", "metric": "step: e"}],
      "neighbors": [{"name": "success", "metric": "return"},
                    {"name": "drift", "metric": "final: d", "change": "absolute", "goal_size": 0.02},
                    {"name": "toppled", "metric": "outcome: toppled", "change": "absolute"},
                    {"name": "tilt", "metric": "final: t", "change": "absolute", "tolerance": 0.003}]}


def test_min_effect_absolute_default_is_a_fraction_of_the_goal():
    from armedit.workflow import member, min_effect
    assert min_effect(_T, member(_G, "px"), _G)[0] == pytest.approx(0.0025)      # 0.25 x its own goal 0.01 m
    assert min_effect(_T, member(_G, "py"), _G)[0] == pytest.approx(0.01)        # 0.25 x the group's goal 0.04
    assert min_effect(_T, member(_G, "pz"), _G) == (0.005, "min_effect in group.yaml")   # explicit wins
    assert min_effect(_T, member(_G, "effort"), _G)[0] == 0.02                   # relative: unchanged
    assert min_effect({"localize_min_effect": 0.02}, member(_G, "px"), _G)[0] == pytest.approx(0.0025)  # old run files


def test_keep_tolerance_for_absolute_behaviors():
    from armedit.workflow import keep_tol, neighbor_tol
    assert keep_tol(_G, _T, "success") == (0.1, "neighbor_tol")                  # relative
    assert keep_tol(_G, _T, "drift")[0] == pytest.approx(0.005)                  # its own min_effect, not 10 cm
    assert "min_effect" in keep_tol(_G, _T, "drift")[1]
    assert keep_tol(_G, _T, "toppled")[0] == 0.1                                 # an outcome rate keeps neighbor_tol
    assert keep_tol(_G, _T, "tilt") == (0.003, "tolerance in group.yaml")
    assert keep_tol(_G, _T, "px")[0] == pytest.approx(0.0025)                    # a member in `keep`
    assert neighbor_tol(_G, _T) == {"success": 0.1, "drift": pytest.approx(0.005), "toppled": 0.1, "tilt": 0.003}
    # sensitivity's safe(): a 1 cm drift is now unsafe (it passed with the old 0.1 = 10 cm default)
    st = {"mean_return": 1.0}
    assert not B.safe(st, st, {"edit_return_frac": 0.9, "edit_max_outcome_rise": 0.05}, {"drift": 0.01}, neighbor_tol(_G, _T))


# ---------------------------------------------------------------- rollouts never hang on a dead worker

_DYING = """
import os, multiprocessing, sys
from armedit.policy import MLPPolicy
import torch
NAME, DESCRIPTION, ACTIONS = "dying", "test", ["a", "b"]
VARIABLES = {"x": (lambda o: o[:, 0], "continuous")}
def load_policy():
    torch.manual_seed(0)
    return MLPPolicy([3, 4, 2], "relu", "tanh").eval()
def make_env():
    if multiprocessing.current_process().name != "MainProcess":
        os._exit(3)                    # a worker dies (as if killed, or out of memory)
    raise RuntimeError("only workers run episodes in this test")
"""


def test_runner_raises_instead_of_hanging_when_a_worker_dies(tmp_path):
    """multiprocessing.Pool.map waits forever when a worker dies; the executor raises BrokenProcessPool."""
    from concurrent.futures.process import BrokenProcessPool
    from armedit.rollouts import Runner
    from armedit.task import Task
    (tmp_path / "tasks").mkdir()
    f = tmp_path / "tasks" / "dying.py"
    f.write_text(_DYING, encoding="utf-8")
    r = Runner(Task(f), tmp_path, workers=2)
    try:
        with pytest.raises(BrokenProcessPool):
            r.many([1, 2, 3, 4], [None])
    finally:
        r.close()
        r.db.close()


# ---------------------------------------------------------------- coupling: input-layer null, output names

def test_coupling_input_direction_null_is_single_inputs():
    from armedit.workflow import direction_null_vectors
    vs, kind = direction_null_vectors("input", 5, 12, np.random.default_rng(1))
    assert kind == "single_input_dims" and len(vs) == 5
    assert np.array_equal(np.array(vs), np.eye(5))
    vs, kind = direction_null_vectors("input", 100, 12, np.random.default_rng(1))       # many inputs: a sample
    assert len(vs) == 12 and all(v.sum() == 1 and v.max() == 1 for v in vs)
    vs, kind = direction_null_vectors("L1", 32, 4, np.random.default_rng(1))
    assert kind == "random_dense_directions"
    want = np.random.default_rng(1)                                                    # same draws as before
    assert all(np.array_equal(v, want.standard_normal(32)) for v in vs)


def test_coupling_effects_named_by_what_was_done():
    from armedit.workflow import coupling_effect_fields
    e = {"px": 0.01}
    new = coupling_effect_fields({"id": "U.lift", "kind": "new_unit"}, e, "new unit added ...")
    assert new == {"effects": e, "how": "new unit added ..."}
    unit = coupling_effect_fields({"id": "L2.n3", "kind": "single"}, e, "units switched off ...")
    assert unit["effects"] == unit["effects_off_everywhere"] == e


# ---------------------------------------------------------------- verdict: failure modes; unit-free groups

def _group_dir(tmp_path, cands=True):
    gdir = B.group_dir(tmp_path, "g")
    B.write_yaml(gdir / "group.yaml", {"name": "g", "goal_size": 0.01,
                                       "members": [{"name": "px", "metric": "final: x", "change": "absolute"}]})
    if cands:
        import json as _json
        (gdir / "candidates.json").write_text(_json.dumps({"candidates": {"L1.n5": {"layer": "L1", "units": [5], "by_member": {
            "px": {"effect": 0.03, "all_effects_when_off_in_scope": {"px": 0.03, "return_frac": 0.4}}}}},
            "members": {"px": {"candidates": ["L1.n5"]}}}))
        B.write_yaml(B.card_path(gdir, "L1.n5"), {"id": "L1.n5", "layer": "L1", "units": [5], "kind": "single"})
    return gdir


def test_verdict_failure_mode_closes_a_candidate(tmp_path):
    from types import SimpleNamespace
    from armedit import workflow as W
    gdir = _group_dir(tmp_path)
    W._record_cards(gdir, B.load_group(gdir))
    assert not B.status(gdir)["checkpoints"]["3_mechanism"]["passed"]
    out = W.verdict({"run": tmp_path}, SimpleNamespace(group="g", cand="L1.n5", kind="failure_mode",
                                                       reason="off: success 40%", member=None))
    assert out["localize_evidence"]["px"]["return_frac_when_off_in_scope"] == 0.4
    gaps = B.read_yaml(gdir / "gaps.yaml")
    assert gaps[0]["kind"] == "failure_mode" and W.failure_mode_ids(gaps) == {"L1.n5"}
    assert B.load_card(gdir, "L1.n5")["verdict"]["kind"] == "failure_mode"
    cp = B.status(gdir)["checkpoints"]
    assert all(cp[s]["passed"] for s in ("3_mechanism", "4_coupling", "5_sensitivity"))
    assert cp["4_coupling"]["checks"]["L1.n5"]["value"] == "failure_mode"
    with pytest.raises(SystemExit):                       # a member is not a candidate
        W.verdict({"run": tmp_path}, SimpleNamespace(group="g", cand="px", kind="failure_mode", reason="x", member=None))


def test_unit_free_group_skips_localize_and_subsets(tmp_path):
    from armedit import workflow as W
    gdir = _group_dir(tmp_path, cands=False)
    B.write_yaml(B.card_path(gdir, "U.lift"), {"id": "U.lift", "kind": "new_unit"})
    assert W.mark_unit_free(gdir) == []                   # step 1 has not passed yet
    B.record(gdir, "1_group", True, {}, "localize")
    assert W.mark_unit_free(gdir) == ["2_localize", "2b_subsets"]
    cp = B.status(gdir)["checkpoints"]
    assert cp["2b_subsets"]["not_applicable"] and cp["2b_subsets"]["passed"]
    B.gate(gdir, ["2b_subsets"])                          # no --force-reason needed
    assert not (gdir / "decisions.md").exists()           # nothing was forced
    assert W.mark_unit_free(gdir) == []                   # idempotent
    gdir2 = _group_dir(tmp_path / "other")                # a localized group is not unit-free
    B.record(gdir2, "1_group", True, {}, "localize")
    B.write_yaml(B.card_path(gdir2, "D.x"), {"id": "D.x", "kind": "direction"})
    assert W.mark_unit_free(gdir2) == []


# ---------------------------------------------------------------- shift gated by an added unit

def test_shift_gated_by_added_unit(pol, obs):
    from armedit.workflow import resolve_unit_gates
    det = _shift_op(np.zeros(32))                      # U.u in L1, a pure detector here (amount 0)
    det["amount"] = 0.0
    vec = np.random.default_rng(10).standard_normal(32) * 0.3
    sh = {"op": "shift", "layer": "L1", "vector": vec.tolist(), "amount": 0.8, "gate": "U.u"}
    e, log = edit.apply(pol, [det, sh])
    raw1 = forward(e, obs)[0]
    _, acts0, _ = forward(pol, obs)
    s = np.clip(5 * (obs[:, 0] - 0.2), 0, 1)
    expect = _tail(pol, 0, acts0["L1"] + 0.8 * s[:, None] * vec[None, :])
    assert np.abs(raw1 - expect).max() < 1e-5
    assert edit.identical(edit.undo(e, log), pol)
    # the same shift as a `run` intervention, with the unit added by the edit ops
    spec = resolve_unit_gates(pol, [{"layer": "L1", "op": "shift", "vector": vec.tolist(), "amount": 0.8, "gate": "U.u"}],
                              [det])
    assert spec[0]["gate"] == [[32, 1.0], [33, -1.0]] and len(spec[0]["vector"]) == 34
    pre, _ = edit.apply(pol, [det])
    assert np.abs(forward(pre, obs, spec)[0] - raw1).max() < 1e-5
    with pytest.raises(ValueError):                    # no such added unit
        edit.apply(pol, [{**sh, "gate": "U.nope"}])


def test_resolve_ops_keeps_added_unit_gate():
    from armedit.workflow import resolve_ops
    ops = resolve_ops(_NamedTask, [{"op": "shift", "layer": "L1", "vector": [0.0] * 4, "gate": "U.a"},
                                   {"op": "shift", "layer": "input", "vector": [0.0] * 8, "gate": "holding"}])
    assert ops[0]["gate"] == "U.a" and ops[1]["gate"] == 6


def test_whole_network_edit_check_refuses_add_unit():
    from armedit.ops.edits import refuse_unitless_ops
    with pytest.raises(SystemExit, match="edit-check --group"):
        refuse_unitless_ops([{"op": "add_unit", "layer": "L1", "name": "x"}])
    refuse_unitless_ops([{"op": "scale_unit", "layer": "L1", "unit": 2, "scale": 0.8}])     # unit ops pass


# ---------------------------------------------------------------- plan-check: corrected prediction, size

def test_corrected_prediction_is_saved_and_tied_to_the_plan(tmp_path):
    from armedit.workflow import _plan_sha1, corrected_prediction
    d = tmp_path
    B.write_yaml(d / "plan.yaml", {"ops": [], "prediction": {"px": 0.02}})
    B.write_yaml(d / "plan_check.yaml", {"plan_sha1": _plan_sha1(d), "prediction": {"px": 0.02}, "corrected": {"px": 0.012}})
    assert corrected_prediction(d) == {"px": 0.012}
    B.write_yaml(d / "plan.yaml", {"ops": [], "prediction": {"px": 0.03}})       # the plan changed: stale
    assert corrected_prediction(d) == {}
    (d / "plan_check.yaml").unlink()
    assert corrected_prediction(d) == {}


def test_plan_size_counts_what_the_plan_touches(pol):
    from armedit.workflow import plan_size
    vec = np.zeros(32)
    vec[[1, 4]] = [0.5, -0.2]
    shift = {"op": "shift", "layer": "L1", "vector": vec.tolist(), "amount": 1.0, "card": "D.x"}
    v, ok = plan_size(pol, [shift], {"D.x": {"kind": "direction"}}, {"D.x": [shift]})
    assert ok and v["scaled_or_biased_units"] == 0 and "16 units touched" in v["shifts"][0] and "L2" in v["shifts"][0]
    au = _shift_op(np.zeros(32))
    v, ok = plan_size(pol, [au], {"U.u": {"kind": "new_unit"}}, {"U.u": [au]})
    assert ok and v["added_units"] == 2
    scales = [{"op": "scale_unit", "layer": "L1", "unit": u, "scale": 0.8} for u in range(6)]
    v, ok = plan_size(pol, scales, {f"L1.n{u}": {"kind": "single"} for u in range(6)},
                      {f"L1.n{u}": [o] for u, o in enumerate(scales)})
    assert not ok and v["scaled_or_biased_units"] == 6
    v, ok = plan_size(pol, scales, {"L1.n0+n1+n2+n3+n4+n5": {"kind": "set"}}, {"L1.n0+n1+n2+n3+n4+n5": scales})
    assert ok


# ---------------------------------------------------------------- flip_input (a 0/1 input read as 1 - x)

# the sorting task's state bank (train/val), copied from the research run folder (read only)
SORT_RUN = HERE / "fixtures" / "so100_sort_run"


@pytest.fixture
def sort_task(monkeypatch, tmp_path_factory):
    """The sorting task, run from a scratch folder holding its state bank at runs/so100/sort/bank, where
    resolve_ops looks without an explicit run directory."""
    from armedit.task import Task
    cwd = tmp_path_factory.mktemp("sort_cwd")
    shutil.copytree(SORT_RUN, cwd / "runs" / "so100" / "sort")
    monkeypatch.chdir(cwd)
    return Task("so100/sort")


def _sort_states(task, n=300):
    from armedit import bank
    o = bank.load(SORT_RUN, "val")["obs"]
    rng = np.random.default_rng(0)
    s = o[rng.choice(len(o), n, replace=False)].copy()
    s[:, task.inputs.index("block_is_red")] = rng.integers(0, 2, n)
    return s


def test_flip_input_reads_one_minus_x(sort_task):
    from armedit.workflow import resolve_ops
    base = sort_task.load_policy()
    ops = resolve_ops(sort_task, [{"op": "flip_input", "input": "block_is_red", "amount": 1}])
    i = sort_task.inputs.index("block_is_red")
    assert ops[0]["input"] == i
    e, _ = edit.apply(base, ops)
    s = _sort_states(sort_task)
    s1 = s.copy()
    s1[:, i] = 1 - s1[:, i]
    assert np.abs(forward(e, s)[0] - forward(base, s1)[0]).max() < 1e-5
    # in between: x + a (1 - 2x)
    e, _ = edit.apply(base, resolve_ops(sort_task, [{"op": "flip_input", "input": i, "amount": 0.3}]))
    s2 = s.copy()
    s2[:, i] = s[:, i] + 0.3 * (1 - 2 * s[:, i])
    assert np.abs(forward(e, s)[0] - forward(base, s2)[0]).max() < 1e-5


def test_flip_input_undo_identical(sort_task):
    from armedit.workflow import resolve_ops
    base = sort_task.load_policy()
    for a in (1, 0.4):
        ops = resolve_ops(sort_task, [{"op": "flip_input", "input": "block_is_red", "amount": a}])
        e, log = edit.apply(base, ops)
        assert not edit.identical(e, base)
        assert edit.identical(edit.undo(e, log), base)


def test_flip_input_refuses_non_binary(sort_task):
    from armedit.workflow import resolve_ops
    with pytest.raises(SystemExit) as ex:
        resolve_ops(sort_task, [{"op": "flip_input", "input": "grip_x", "amount": 1}])
    assert "block_is_red" in str(ex.value) and "holding" in str(ex.value)
    for bad in (1.5, -0.1):
        with pytest.raises(SystemExit):
            resolve_ops(sort_task, [{"op": "flip_input", "input": "block_is_red", "amount": bad}])
    with pytest.raises(SystemExit):
        resolve_ops(sort_task, [{"op": "flip_input", "input": "no_such_input", "amount": 1}])


def test_flip_input_amount_zero_is_identity(sort_task):
    from armedit.workflow import resolve_ops
    base = sort_task.load_policy()
    e, _ = edit.apply(base, resolve_ops(sort_task, [{"op": "flip_input", "input": "block_is_red", "amount": 0}]))
    assert edit.identical(e, base)


def test_plan_check_counts_flip_as_no_hidden_units(pol):
    from armedit.workflow import plan_size
    flip = {"op": "flip_input", "layer": "input", "input": 6, "amount": 1.0, "card": "I.holding"}
    v, ok = plan_size(pol, [flip], {"I.holding": {"kind": "input"}}, {"I.holding": [flip]})
    assert ok and v["scaled_or_biased_units"] == 0 and v["added_units"] == 0 and "flips" in v
    scales = [{"op": "scale_unit", "layer": "L1", "unit": u, "scale": 0.8} for u in range(5)]
    v, ok = plan_size(pol, scales + [flip], {**{f"L1.n{u}": {"kind": "single"} for u in range(5)},
                                             "I.holding": {"kind": "input"}},
                      {**{f"L1.n{u}": [o] for u, o in enumerate(scales)}, "I.holding": [flip]})
    assert ok and v["scaled_or_biased_units"] == 5


def test_flip_input_card_and_unit_free_group(tmp_path, sort_task):
    from armedit import workflow as W
    card = W.input_card(sort_task, "I.block_is_red", run=SORT_RUN)
    assert card == {"id": "I.block_is_red", "kind": "input", "layer": "input", "input": "block_is_red",
                    "input_index": sort_task.inputs.index("block_is_red")}
    with pytest.raises(SystemExit, match="holding"):
        W.input_card(sort_task, "I.grip_x", run=SORT_RUN)
    gdir = _group_dir(tmp_path, cands=False)
    B.write_yaml(B.card_path(gdir, "I.block_is_red"), card)
    B.record(gdir, "1_group", True, {}, "localize")
    assert W.mark_unit_free(gdir) == ["2_localize", "2b_subsets"]
    W._record_cards(gdir, B.load_group(gdir))
    cp = B.status(gdir)["checkpoints"]
    assert cp["3_mechanism"]["passed"] and not cp["4_coupling"]["passed"]
    assert W.coupling_effect_fields(card, {"a": 1}, "flipped") == {"effects": {"a": 1}, "how": "flipped"}


def test_whole_network_edit_check_refuses_flip_input():
    from armedit.ops.edits import refuse_unitless_ops
    with pytest.raises(SystemExit, match="edit-check --group"):
        refuse_unitless_ops([{"op": "flip_input", "input": 3, "amount": 1}])


# ---------------------------------------------------------------- request.yaml `redefines` (outcomes the request changes)

_TS = {"edit_return_frac": 0.9, "edit_max_outcome_rise": 0.05}
_BASE = {"mean_return": 0.98, "outcome_success": 0.98, "outcome_timeout": 0.02}
_FLIPPED = {"mean_return": 0.0, "outcome_wrong_bin": 0.98, "outcome_timeout": 0.02}


def test_safe_skips_only_redefined_names():
    assert not B.safe(_FLIPPED, _BASE, _TS)
    assert not B.safe(_FLIPPED, _BASE, _TS, redefines=["wrong_bin"])           # return still gated
    assert not B.safe(_FLIPPED, _BASE, _TS, redefines=["return"])              # wrong_bin still gated
    assert B.safe(_FLIPPED, _BASE, _TS, redefines=["wrong_bin", "return"])
    dropped = {**_FLIPPED, "outcome_dropped": 0.10}                           # another bad outcome rises 10 points
    assert not B.safe(dropped, _BASE, _TS, redefines=["wrong_bin", "return"])


def test_edit_check_safety_with_redefines():
    from armedit.workflow import edit_safety_checks
    c = edit_safety_checks(_BASE, _FLIPPED, _TS, ["wrong_bin", "return"])
    assert c["safe"]["ok"]
    assert c["redefined:wrong_bin"]["ok"] and abs(c["redefined:wrong_bin"]["value"]["change"] - 0.98) < 1e-9
    assert c["redefined:return"]["ok"] and c["redefined:return"]["value"]["return_frac"] == 0.0
    c = edit_safety_checks(_BASE, {**_FLIPPED, "outcome_dropped": 0.10}, _TS, ["wrong_bin", "return"])
    assert not c["safe"]["ok"]
    assert not edit_safety_checks(_BASE, _FLIPPED, _TS, [])["safe"]["ok"]


def test_request_check_refuses_redefines_in_keep_or_unknown(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from armedit import workflow as W
    gdir = _group_dir(tmp_path, cands=False)

    class _R:
        def stats(self, seeds, *a):
            return dict(_BASE)
    g = B.load_group(gdir)
    monkeypatch.setattr(W, "open_group", lambda ctx, name, need=None, force=None: (gdir, g, _R()))
    # request-check also checks the rulebook's reach in the requested direction (plan 2026-12-11 method fixes):
    # a rulebook that reaches the request, so only the redefines checks are tested here
    B.write_yaml(gdir / "rulebook.yaml", {"group": "g", "members": {"px": {"candidates": [], "reach": {
        "card": "L1.n5", "change": 0.02, "change_abs": 0.02, "increase": {"card": "L1.n5", "change": 0.02},
        "decrease": None}}}})
    ctx = {"task": SimpleNamespace(seeds={"val_rollouts": range(3)}, mod=SimpleNamespace()), "run": tmp_path,
           "T": {**_TS, "goal_tolerance": 0.15}}
    args = SimpleNamespace(group="g", name="e", force_reason=None)
    req = {"request": "x", "change": [{"member": "px", "direction": "increase", "size": 0.01}]}
    (gdir / "edits" / "e").mkdir(parents=True)
    B.write_yaml(gdir / "edits" / "e" / "request.yaml", {**req, "keep": ["timeout"], "redefines": ["timeout", "return"]})
    out = W.request_check(ctx, args)
    assert not out["passed"] and "redefines:timeout" in out["failed"] and "redefines:return" not in out["failed"]
    B.write_yaml(gdir / "edits" / "e" / "request.yaml", {**req, "redefines": ["no_such_outcome"]})
    out = W.request_check(ctx, args)
    assert not out["passed"] and out["failed"] == ["redefines:no_such_outcome"]
    B.write_yaml(gdir / "edits" / "e" / "request.yaml", {**req, "redefines": ["success", "return"]})
    assert W.request_check(ctx, args)["passed"]


def test_sensitivity_flip_safe_range_with_redefines(tmp_path, sort_task):
    """The sorting flip's dose curve (rollouts in a scratch run dir; only the bank is copied)."""
    from types import SimpleNamespace
    from armedit import workflow as W
    from armedit.checks import thresholds
    (tmp_path / "bank").mkdir()
    for f in ("train.npz", "val.npz"):
        shutil.copy(SORT_RUN / "bank" / f, tmp_path / "bank" / f)
    gdir = B.group_dir(tmp_path, "bins")
    B.write_yaml(gdir / "group.yaml", {"name": "bins", "goal_size": 0.5, "members": [
        {"name": "red_wrong", "metric": "wrongbin_red", "change": "absolute", "goal_size": 0.5,
         "targets": ["Rotation", "Pitch", "Elbow", "Wrist_Pitch"]}]})
    B.record(gdir, "1_group", True, {}, "localize")
    ctx = {"task": sort_task, "run": tmp_path, "T": thresholds(tmp_path), "argv": []}
    args = SimpleNamespace(group="bins", cand="I.block_is_red", op="flip_input", grid=None, gate=None, outputs=None,
                           force_reason=None, redefines=None)          # the default grid 0,0.25,0.5,0.75,1
    out = W.sensitivity(ctx, args)
    assert out["safe_range"][1] < 1.0 and "safe_range_flipped" not in out and 1.0 in out["unsafe_values"]
    args.redefines = "wrong_bin,return"
    out = W.sensitivity(ctx, args)
    # the full flip is safe once wrong_bin and the return are redefined; amounts in between may not be (the input is
    # then read as ~0.5), so the safe interval ending at 1 is recorded as safe_range_flipped
    srf = out.get("safe_range_flipped") or out["safe_range"]
    assert srf[0] <= 1.0 <= srf[1] and 1.0 not in out["unsafe_values"] and out["redefines"] == ["wrong_bin", "return"]
    card = {"sensitivity": out}
    assert W._in_range(card, {"op": "flip_input", "input": 18, "amount": 1.0})[0]
    assert B.load_card(gdir, "I.block_is_red")["sensitivity"]["redefines"] == ["wrong_bin", "return"]
    args.redefines = "no_such_outcome"
    with pytest.raises(SystemExit, match="no_such_outcome"):
        W.sensitivity(ctx, args)
