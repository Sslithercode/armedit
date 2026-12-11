import json
import os
import time

import pytest

from dashboard import paths
from dashboard.agent import checklist

ROOT = paths.ROOT


def by_key(d):
    return {s["key"]: s for s in d["steps"]}


def test_steps_order():
    assert [k for k, _ in checklist.STEPS][:3] == ["setup", "1_group", "2_localize"]
    assert len(checklist.STEPS) == 11


def test_stacking_placement_all_passed():
    s = by_key(checklist.build(ROOT / "runs" / "so100_stack", "placement"))
    assert all(v["state"] == "passed" for v in s.values())
    assert s["1_group"]["approval"] == "assumed" and s["7_plan"]["approval"] == "assumed"
    assert "+1.13" in s["8_edit"]["summary"]


def test_sorting_placement_forced_and_failed():
    s = by_key(checklist.build(ROOT / "runs" / "so100_sort", "placement"))
    assert s["2_localize"]["state"] == "forced" and s["7_plan"]["state"] == "forced"
    assert s["8_edit"]["state"] == "failed"


def test_setup_only(tmp_path):
    (tmp_path / "setup.json").write_text(json.dumps({"task": "x"}), encoding="utf-8")
    d = checklist.build(tmp_path, None)
    s = by_key(d)
    assert d["group"] is None and s["setup"]["state"] == "passed"
    assert all(v["state"] == "pending" for k, v in s.items() if k != "setup")


def test_empty_run_dir(tmp_path):
    d = checklist.build(tmp_path, None)
    assert all(v["state"] == "pending" for v in d["steps"])


def test_two_groups_follow_newer(tmp_path):
    (tmp_path / "setup.json").write_text("{}", encoding="utf-8")
    for i, g in enumerate(("old", "new")):
        d = tmp_path / "groups" / g
        d.mkdir(parents=True)
        f = d / "status.yaml"
        f.write_text("checkpoints:\n  1_group: {passed: true, checks: {a: {ok: true, value: 1}}}\n" if g == "new"
                     else "checkpoints: {}\n", encoding="utf-8")
        os.utime(f, (time.time() + i * 10, time.time() + i * 10))
    d = checklist.build(tmp_path, None)
    assert d["group"] == "new" and by_key(d)["1_group"]["state"] == "passed"


def test_not_applicable_is_skipped(tmp_path):
    g = tmp_path / "groups" / "g"
    g.mkdir(parents=True)
    (g / "status.yaml").write_text("checkpoints:\n  4_coupling: not_applicable\n", encoding="utf-8")
    assert by_key(checklist.build(tmp_path, "g"))["4_coupling"]["state"] == "skipped"


def test_history_route():
    from fastapi.testclient import TestClient

    from dashboard import server
    c = TestClient(server.app)
    r = c.get("/api/history/so100_stack/placement")
    assert r.status_code == 200 and r.json()["group"] == "placement" and len(r.json()["steps"]) == 11
    assert c.get("/api/history/so100_stack/nope").status_code == 404
    assert c.get("/api/history/nope/placement").status_code == 404


def test_non_position_goal_has_no_unit(tmp_path):
    g = tmp_path / "groups" / "g"
    g.mkdir(parents=True)
    (g / "status.yaml").write_text("""checkpoints:
  8_edit:
    passed: true
    checks:
      goal:placed_right:
        value: {measured: 0.98, requested_size: 0.5, direction: increase, tolerance: 0.15}
        ok: true
""", encoding="utf-8")
    sm = by_key(checklist.build(tmp_path, "g"))["8_edit"]["summary"]
    assert "+0.98" in sm and "cm" not in sm
