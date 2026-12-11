"""Checks that passed when they should have failed (docs/superpowers/plans/2026-12-11-armedit-method-fixes.md, Task 1):
edit-check beats_random / undo_exact, the rulebook's per-direction reach, request-check reach, plan-check goal.

    uv run python -m pytest tests/test_method_fixes.py -q
"""

from types import SimpleNamespace

import pytest

from armedit import behavior as B
from armedit import workflow as W

TOL = 0.15


# ---------------------------------------------------------------- edit-check

def test_beats_random_weak_but_beaten_fails():
    c = W.beats_random_check(-0.0046, 0.0174, 3, 5, n_random=10)
    assert c["ok"] is False and c["weak"] is True
    assert c["value"]["edit"] == -0.0046 and c["value"]["best_safe_random"] == 0.0174
    assert "only 3 of 10" in c["weak_reason"]


def test_beats_random_no_safe_stays_ok():
    c = W.beats_random_check(0.0398, None, 0, 5, n_random=10)
    assert c["ok"] is True and c["weak"] is True
    # exactly the golden lower_release record
    assert c == {"value": {"edit": 0.0398, "best_safe_random": None, "safe_random": 0, "random_edits": 10},
                 "need": "beats every safe random edit of the same shape (>= 5 safe random edits to compare with)",
                 "ok": True, "weak": True,
                 "weak_reason": "only 0 of 10 random edits were safe (< min_safe_random 5): too few to compare with"}


def test_beats_random_enough_safe():
    assert W.beats_random_check(0.03, 0.01, 6, 5, n_random=10)["ok"] is True
    c = W.beats_random_check(0.005, 0.01, 6, 5, n_random=10)
    assert c["ok"] is False and "weak" not in c


def test_undo_exact_value_is_bool():
    for v in (True, False):
        c = W.undo_exact_check(v)
        assert c["value"] is v and c["ok"] is v


# ---------------------------------------------------------------- the rulebook's reach, per direction

def _card(cid, rows, op="scale", other=None):
    sens = {"op": op, "gate": None, "curve": rows}
    if other:
        sens["other_curves"] = other
    return {"id": cid, "sensitivity": sens}


def test_reach_per_direction():
    cs = {"A": _card("A", [{"value": 0.5, "safe": True, "member_change": {"m": 0.02}},
                           {"value": 0.8, "safe": False, "member_change": {"m": 0.09}}]),
          "B": _card("B", [{"value": -1.0, "safe": True, "member_change": {"m": -0.035}}], op="shift")}
    r = W._reach(cs, "m")
    assert r["increase"]["change"] == 0.02 and r["increase"]["card"] == "A" and r["increase"]["dose"] == 0.5
    assert r["decrease"]["change"] == -0.035 and r["decrease"]["card"] == "B" and r["decrease"]["op"] == "shift"
    # today's overall best fields stay
    assert r["card"] == "B" and r["change"] == -0.035 and r["change_abs"] == 0.035 and r["op"] == "shift"


def test_reach_one_direction_only_and_none():
    cs = {"A": _card("A", [{"value": 0.5, "safe": True, "member_change": {"m": 0.02}}])}
    r = W._reach(cs, "m")
    assert r["increase"]["change"] == 0.02 and r["decrease"] is None
    assert W._reach({"A": _card("A", [{"value": 1, "safe": False, "member_change": {"m": 0.2}}])}, "m") is None


# ---------------------------------------------------------------- request-check: reach in the requested direction

_ONLY_DOWN = {"card": "B", "op": "shift", "gate": None, "dose": -1.0, "change": -0.035, "change_abs": 0.035,
              "increase": None,
              "decrease": {"card": "B", "op": "shift", "gate": None, "dose": -1.0, "change": -0.035}}


def test_reach_request_check_helper():
    c = W.reach_request_check(_ONLY_DOWN, "increase", 0.03, TOL, gap=False)
    assert not c["ok"]
    assert "increase" in c["need"] and "0.035" in c["need"]          # names both directions' reachable size
    assert W.reach_request_check(_ONLY_DOWN, "decrease", 0.03, TOL, gap=False)["ok"]
    # short in the requested direction: 0.02 < 0.85 x 0.03
    short = {**_ONLY_DOWN, "decrease": {**_ONLY_DOWN["decrease"], "change": -0.02}}
    assert not W.reach_request_check(short, "decrease", 0.03, TOL, gap=False)["ok"]
    assert not W.reach_request_check(None, "decrease", 0.03, TOL, gap=False)["ok"]


def test_reach_request_check_old_rulebook_falls_back_to_change_sign():
    old = {"card": "U.left_x", "op": "add_unit", "gate": None, "dose": -0.045, "change": 0.0323, "change_abs": 0.0323}
    c = W.reach_request_check(old, "decrease", 0.03, TOL, gap=False)       # the red_release_y case
    assert not c["ok"]
    assert W.reach_request_check(old, "increase", 0.03, TOL, gap=False)["ok"]


def _request_setup(tmp_path, monkeypatch, reach=None, gaps=None, status_reach=None):
    gdir = B.group_dir(tmp_path, "g")
    B.write_yaml(gdir / "group.yaml", {"name": "g", "goal_size": 0.03,
                                       "members": [{"name": "px", "metric": "final: x", "change": "absolute"}]})
    if reach is not None:
        B.write_yaml(gdir / "rulebook.yaml", {"group": "g", "members": {"px": {"candidates": [], "reach": reach}}})
    else:
        B.write_yaml(gdir / "rulebook.yaml", {"group": "g", "members": {"px": {"candidates": []}}})
    if status_reach is not None:
        B.record(gdir, "A_rulebook", True, {"reach:px": B.chk(status_reach, "x", True)}, "final-eval")
    if gaps:
        B.write_yaml(gdir / "gaps.yaml", gaps)
    base = {"mean_return": 0.98, "outcome_success": 0.98}

    class _R:
        def stats(self, seeds, *a):
            return dict(base)
    g = B.load_group(gdir)
    monkeypatch.setattr(W, "open_group", lambda ctx, name, need=None, force=None: (gdir, g, _R()))
    ctx = {"task": SimpleNamespace(seeds={"val_rollouts": range(3)}, mod=SimpleNamespace()), "run": tmp_path,
           "T": {"edit_return_frac": 0.9, "edit_max_outcome_rise": 0.05, "goal_tolerance": TOL}}
    (gdir / "edits" / "e").mkdir(parents=True)
    return gdir, ctx, SimpleNamespace(group="g", name="e", force_reason=None)


def _write_req(gdir, direction):
    B.write_yaml(gdir / "edits" / "e" / "request.yaml",
                 {"request": "x", "change": [{"member": "px", "direction": direction, "size": 0.03}]})


def test_request_check_wrong_direction_fails(tmp_path, monkeypatch):
    gdir, ctx, args = _request_setup(tmp_path, monkeypatch, reach=_ONLY_DOWN)
    _write_req(gdir, "increase")
    out = W.request_check(ctx, args)
    assert not out["passed"] and out["failed"] == ["reach:px"]
    st = B.status(gdir)["checkpoints"]["6_request"]["checks"]["reach:px"]
    assert "increase" in st["need"] and "decrease" in st["need"] and "0.035" in st["need"]
    _write_req(gdir, "decrease")
    assert W.request_check(ctx, args)["passed"]


def test_request_check_old_status_reach_fallback(tmp_path, monkeypatch):
    """A rulebook written before the per-direction reach: the A_rulebook checkpoint's reach value (overall best)."""
    old = {"card": "U.left_x", "op": "add_unit", "gate": None, "dose": -0.045, "change": 0.0323, "change_abs": 0.0323}
    gdir, ctx, args = _request_setup(tmp_path, monkeypatch, status_reach=old)
    _write_req(gdir, "decrease")
    out = W.request_check(ctx, args)
    assert not out["passed"] and out["failed"] == ["reach:px"]
    _write_req(gdir, "increase")
    assert W.request_check(ctx, args)["passed"]


def test_request_check_gap_reachable_passes(tmp_path, monkeypatch):
    gdir, ctx, args = _request_setup(tmp_path, monkeypatch, reach=_ONLY_DOWN,
                                     gaps=[{"unit": "px", "reason": "can't be moved further safely"}])
    _write_req(gdir, "decrease")                          # -0.035 reaches 0.85 x 0.03
    out = W.request_check(ctx, args)
    assert out["passed"], out
    c = B.status(gdir)["checkpoints"]["6_request"]["checks"]["reach:px"]
    assert c["ok"] and c["value"]["recorded_gap"] is True


def test_request_check_gap_unreachable_fails(tmp_path, monkeypatch):
    """A recorded gap means the rulebook knows the change can't be reached safely: request-check refuses it."""
    gdir, ctx, args = _request_setup(tmp_path, monkeypatch, reach=_ONLY_DOWN,
                                     gaps=[{"unit": "px", "reason": "can't be moved that far safely"}])
    _write_req(gdir, "increase")
    out = W.request_check(ctx, args)
    assert not out["passed"] and out["failed"] == ["reach:px"]
    c = B.status(gdir)["checkpoints"]["6_request"]["checks"]["reach:px"]
    assert c["value"]["recorded_gap"] is True
    assert "none in the requested direction" in c["need"] and "tell the user" in c["need"] and "shrink" in c["need"]
    short = {**_ONLY_DOWN, "decrease": {**_ONLY_DOWN["decrease"], "change": -0.02}}
    c = W.reach_request_check(short, "decrease", 0.03, TOL, gap=True)
    assert not c["ok"] and "-0.02" in c["need"] and "tell the user" in c["need"]


# ---------------------------------------------------------------- plan-check: the prediction reaches the goal

def test_plan_check_opposite_prediction_fails():
    c = W.goal_check(-0.0027, "increase", 0.03, TOL)
    assert not c["ok"]
    assert "the plan can't reach the goal: re-plan from the dose curves, or tell the user the largest safe change" in c["need"]
    # no rulebook reach in the requested direction: say so, never fall back to the plan's own prediction
    assert "(none in the requested direction)" in c["need"] and "-0.0027)" not in c["need"]
    assert "(0.02)" in W.goal_check(-0.0027, "increase", 0.03, TOL, largest=0.02)["need"]


def test_plan_check_short_prediction_fails():
    assert not W.goal_check(0.0213, "increase", 0.03, TOL)["ok"]


def test_plan_check_goal_met_passes():
    assert W.goal_check(0.026, "increase", 0.03, TOL)["ok"]               # >= 0.85 x 0.03 = 0.0255
    assert W.goal_check(-0.0397, "decrease", 0.035, TOL)["ok"]            # lower_release
    assert not W.goal_check(None, "increase", 0.03, TOL)["ok"]
