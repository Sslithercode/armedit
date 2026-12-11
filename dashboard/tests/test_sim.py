import numpy as np

from dashboard import content, paths, sim  # noqa: F401  (paths puts armedit on sys.path)
from armedit.task import Task  # noqa: E402


def test_dashboard_episode_reproduces_the_library_episode():
    from armedit.rollouts import run_episode as lib_run
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    seed = sim.val_seeds("so100_stack")[0]
    ours = sim.run_episode("so100_stack", seed, e["ops"], e["cards"])
    pol = sim.build_policy("so100_stack", e["ops"])
    ref = lib_run(Task(paths.TASKS["so100_stack"]["adapter"]), pol, seed, record=True)
    assert ours["outcome"] == ref["outcome"] and ours["steps"] == ref["length"]
    assert np.allclose(ours["obs"], ref["_states"], atol=1e-6)   # every pre-step observation identical


def test_episode_record_shapes_and_phases():
    r = sim.run_episode("so100_stack", 100, None, [])
    assert len(r["poses"]) == r["steps"] == len(r["phase"])
    assert len(r["poses"][0]) == len(r["bodies"]) and len(r["poses"][0][0]) == 7
    assert set(r["phase"]) <= {"reach", "grasp", "carry", "place", "home"} and "carry" in r["phase"]


def test_activity_traces_for_each_card_kind():
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    r = sim.run_episode("so100_stack", 100, e["ops"], e["cards"], group="placement")
    kinds = {c["kind"] for c in e["cards"]}
    assert "direction" in kinds or "unit" in kinds
    for c in e["cards"]:
        assert len(r["activity"][c["id"]]) == r["steps"]
    assert any(np.any(np.asarray(v) != 0) for v in r["activity"].values())


def test_direction_card_without_group_gets_zero_trace():
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    r = sim.run_episode("so100_stack", 100, e["ops"], e["cards"])
    for c in e["cards"]:   # units and sets come from the id; directions need the group's card file
        flat = not np.any(np.asarray(r["activity"][c["id"]]))
        assert flat == (c["kind"] == "direction")


def test_edited_stack_lands_about_one_cm_left_on_average():
    m = sim.batch_mean("so100_stack", sim.val_seeds("so100_stack")[:10], content.load_edit("so100_stack", "placement", "left_1cm")["ops"])
    assert 0.6 < m["mean"] < 1.6


def test_failed_episode_readout_names_the_outcome():
    class E:  # stand-in env
        def placement(self): return np.array([0.01, 0.0, 0.0])
    r = sim.readout("so100_stack", E(), "timeout")
    assert r["value"] is None and r["text"].startswith("timeout")


def test_sort_readout_value_is_signed_dx_from_bin_centre():
    from so100_sort import BIN
    r = sim.run_episode("so100_sort", 100, None, [])
    assert r["outcome"] == "success"          # precondition: seed 100 lands in its bin
    red = r["obs"][0][sim._task("so100_sort").inputs.index("block_is_red")] > 0.5
    assert "from the bin centre" in r["readout"]["text"]
    dx = float(r["readout"]["text"].split("lands ")[1].split(",")[0])
    assert abs(r["readout"]["value"] - dx) < 0.051 and r["readout"]["value"] is not None
    # signed: matches the final block x minus the bin centre (final_obs block_x), not a distance
    bx = r["final_obs"][sim._task("so100_sort").inputs.index("block_x")]
    assert abs(r["readout"]["value"] - (bx - BIN["left" if red else "right"][0]) * 100) < 1e-3


def test_unplaced_block_episode_still_records_everything():
    ops = [{"op": "scale_unit", "layer": "L1", "unit": u, "scale": 0.25} for u in (252, 17, 129, 80, 210, 143, 182, 9)]
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    r = sim.run_episode("so100_stack", 100, ops, e["cards"], group="placement")
    assert r["outcome"] != "success"           # precondition: this broken policy never stacks the block
    n = r["steps"]
    assert n > 0 and len(r["poses"]) == len(r["phase"]) == len(r["obs"]) == n
    assert all(len(v) == n for v in r["activity"].values()) and set(r["activity"]) == {c["id"] for c in e["cards"]}
    assert r["readout"]["value"] is None and r["readout"]["text"] == f"{r['outcome']}: block not placed"


def test_sort_success_readout_reports_x_and_y():
    from so100_sort import BIN

    class E:  # stand-in env: block 2 cm +x, 3 cm -y of the left bin centre
        def target_bin(self): return "left"
        def block(self): return np.array([BIN["left"][0] + 0.02, BIN["left"][1] - 0.03, 0.0])
    r = sim.readout("so100_sort", E(), "success")
    assert abs(r["value"] - 2.0) < 1e-6 and abs(r["value_y"] + 3.0) < 1e-6


def test_batch_mean_sort_returns_mean_y(monkeypatch):
    monkeypatch.setattr(sim, "_batch_job", lambda a: ("success", 1.0, -2.0))
    m = sim.batch_mean("so100_sort", [100], [])
    assert m["mean"] == 1.0 and m["mean_y"] == -2.0


def test_episode_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(sim, "_CACHE", type(sim._CACHE)())
    monkeypatch.setattr(sim, "_episode", lambda *a: {"steps": 0})
    for s in range(80):
        sim.run_episode("so100_stack", s, [], [])
    assert len(sim._CACHE) <= 64
    sim.run_episode("so100_stack", 79, [], [])
    assert len(sim._CACHE) <= 64


def test_broken_pool_is_dropped(monkeypatch):
    from concurrent.futures.process import BrokenProcessPool
    import pytest

    class P:
        down = False
        def map(self, *a): raise BrokenProcessPool("gone")
        def shutdown(self, wait=True, cancel_futures=False): P.down = cancel_futures
    monkeypatch.setattr(sim, "_POOL", P())
    monkeypatch.setattr(sim.os, "cpu_count", lambda: 8)
    with pytest.raises(BrokenProcessPool):
        sim.batch_mean("so100_stack", [100, 101], [])
    assert sim._POOL is None and P.down
