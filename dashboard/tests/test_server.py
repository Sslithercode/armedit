import time
import warnings

import pytest
import yaml
with warnings.catch_warnings():   # starlette nags to use httpx2; the project pins httpx
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from dashboard import paths, server, sim, verify
from dashboard.tests.conftest import START

STACK = {"task": "so100_stack", "group": "placement", "edit": "left_1cm"}


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture
def tmp_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SAVED", tmp_path / "saved")
    return paths.SAVED


def run_body(**kw):
    return {**STACK, "seed": 100, "request_id": 7, "values": {}, **kw}


def test_tasks_scene_and_edit_endpoints(client):
    tasks = {t["task"]: t for t in client.get("/api/tasks").json()}
    assert len(tasks) == 3
    assert (tasks["so100_sort"]["network"], tasks["so100_stack"]["network"]) == ("so100_sort_bc.pt", "so100_stack_bc.pt")
    passed = {(t, e["edit"]): e["passed"] for t, x in tasks.items() for e in x["edits"]}
    assert passed[("so100_sort", "top_left")] is False and passed[("so100_stack", "left_1cm")] is True
    assert passed[("so100_sort", "swap_bins")] is True
    assert all(e["request"] for x in tasks.values() for e in x["edits"])
    assert client.get("/api/scene/so100_stack").json()["meshes"]
    e = client.get("/api/edit/so100_stack/placement/left_1cm").json()
    assert e["cards"][0]["id"] == "D.in_over_x" and e["seeds"] == sim.val_seeds("so100_stack")[:20]


def test_run_echoes_request_id_and_flags_combinations(client):
    b = run_body()
    t0 = time.time()
    r = client.post("/api/run", json=b).json()
    print("first /api/run seconds:", round(time.time() - t0, 2))
    assert r["request_id"] == 7 and r["edited"]["steps"] > 0 and not r["unmeasured_combination"]
    assert r.get("weights_identical") is None
    b["values"] = {"op:0": -0.005, "card:L2.n9": 0.8}
    assert client.post("/api/run", json=b).json()["unmeasured_combination"]


def test_run_out_of_measured_range_still_runs(client):
    r = client.post("/api/run", json=run_body(values={"op:0": -0.03}, request_id=1)).json()
    assert r["edited"]["steps"] > 0


def test_run_undo_matches_original(client):
    r = client.post("/api/run", json=run_body(undo=True)).json()
    assert r["weights_identical"] is True
    assert r["edited"]["outcome"] == r["original"]["outcome"] and r["edited"]["steps"] == r["original"]["steps"]


def test_transport_has_original_only(client):
    r = client.post("/api/run", json={"task": "so100_transport", "group": None, "edit": None, "seed": 100,
                                      "request_id": 1, "values": {}}).json()
    assert r["edited"] is None and r["original"]["steps"] > 0


def test_bad_values_are_422(client):
    assert client.post("/api/run", json=run_body(values={"op:99": 1.0})).status_code == 422
    assert client.post("/api/run", json=run_body(values={"bogus": 1.0})).status_code == 422


def test_save_never_overwrites_or_escapes(client, tmp_saved):
    b = {**STACK, "values": {"op:0": -0.008}, "name": "half_cm"}
    assert client.post("/api/save", json=b).json()["status"] == "unverified"
    rec = yaml.safe_load((tmp_saved / "half_cm" / "record.yaml").read_text(encoding="utf-8"))
    assert rec["status"] == "unverified" and rec["source_edit"] == "left_1cm" and rec["ops"][0]["amount"] == -0.008
    assert (tmp_saved / "half_cm" / "policy.pt").exists()
    assert client.post("/api/save", json=b).status_code == 409
    for bad in ("../evil", "A", "", "x" * 41, "con"):
        assert client.post("/api/save", json={**b, "name": bad}).status_code == 422
    assert not any(p.stat().st_mtime > START for p in (paths.ROOT / "runs").rglob("*"))


def _wait(client, job, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/job/{job}").json()
        if j["state"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_verify_job_updates_status_and_serializes(client, tmp_saved, monkeypatch):
    client.post("/api/save", json={**STACK, "values": {}, "name": "v1"})
    calls = []

    def fake(d):
        calls.append(d)
        time.sleep(0.3)
        return {"status": "verified", "failed_checks": []}
    monkeypatch.setattr(verify, "verify", fake)
    j1 = client.post("/api/verify", json={"name": "v1"}).json()["job"]
    assert client.post("/api/verify", json={"name": "v1"}).json()["job"] == j1
    res = _wait(client, j1)
    assert res["state"] == "done" and res["result"]["status"] == "verified" and len(calls) == 1
    assert yaml.safe_load((tmp_saved / "v1" / "record.yaml").read_text(encoding="utf-8"))["status"] == "verified"
    assert client.post("/api/verify", json={"name": "nope"}).status_code == 404


def test_batch_error_is_reported(client, monkeypatch):
    def boom(*a):
        raise RuntimeError("worker died")
    monkeypatch.setattr(sim, "batch_mean", boom)
    job = client.post("/api/batch", json={**STACK, "values": {}}).json()["job"]
    assert _wait(client, job)["state"] == "error"


def test_index_and_unknown_job(client):
    assert client.get("/api/job/nope").status_code == 404
    assert client.get("/").status_code in (200, 404)


def test_non_handle_direction_slider_carries_the_card_gate():
    ops, _ = server.build_ops("so100_sort", "placement", "top_left", {"card:D.L1.red_y": 0.03})
    assert ops[-1]["gate"] == "n198"


def test_failed_save_leaves_no_folder(client, tmp_saved, monkeypatch):
    from armedit import policy as policy_mod

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(policy_mod, "save_torch", boom)
    with pytest.raises(OSError):
        client.post("/api/save", json={**STACK, "values": {}, "name": "broken"})
    assert not (tmp_saved / "broken").exists()


def test_banner_counts_changes_from_the_original():
    _, n = server.build_ops("so100_sort", "placement", "top_left", {"op:0": 0.0, "op:1": 0.0, "op:2": 0.0})
    assert n == 0                                   # the original network
    e = server._edit("so100_sort", "placement", "top_left")
    saved = {f"op:{i}": v for i, v in e["saved_values"].items()}
    assert server.build_ops("so100_sort", "placement", "top_left", saved)[1] == 0          # the saved edit
    one = {**{k: 0.0 for k in saved}, "op:0": saved["op:0"]}
    assert server.build_ops("so100_sort", "placement", "top_left", one)[1] == 1            # one change alone
    two = {**one, "op:1": saved["op:1"]}
    assert server.build_ops("so100_sort", "placement", "top_left", two)[1] == 2            # unmeasured


def test_flip_run_swaps_bins(client, flip_task):
    r = client.post("/api/run", json={**flip_task, "seed": 100, "values": {"op:0": 1.0}}).json()
    assert r["original"]["outcome"] == "success" and r["edited"]["outcome"] == "wrong_bin"
    obs = r["edited"]["activity"]["I.block_is_red"]
    assert set(round(v) for v in obs) <= {0, 1} and obs[0] != r["original"]["obs"][0][list(sim._task(flip_task["task"]).inputs).index("block_is_red")]
    r0 = client.post("/api/run", json={**flip_task, "seed": 100, "values": {"op:0": 0.0}}).json()
    assert r0["edited"]["outcome"] == "success"


def test_swap_readout_names_the_bin(client):
    r = client.post("/api/run", json={"task": "so100_sort", "group": "bin_swap", "edit": "swap_bins", "seed": 100,
                                      "request_id": 1, "values": {"op:0": 1.0}}).json()
    assert r["edited"]["outcome"] == "wrong_bin"
    t = r["edited"]["readout"]["text"]
    assert "bin" in t and "not placed" not in t and "wrong_bin" in t
