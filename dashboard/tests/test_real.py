"""The Real tab's API, on the MuJoCo stand-in arm (real.FAKE): no hardware."""
import time

import pytest
from fastapi.testclient import TestClient

from dashboard import real
from dashboard.server import app


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(real, "FAKE", True)
    monkeypatch.setattr(real, "CONTROLLER", real.Controller())
    return TestClient(app)


def _wait(c):
    for _ in range(1200):
        s = c.get("/api/real/status").json()
        if not s["busy"]:
            return s
        time.sleep(0.05)
    raise AssertionError("the arm stayed busy")


def test_home_then_run_the_edit(client):
    assert client.post("/api/real/home").status_code == 200
    s = _wait(client)
    assert s["state"] == "idle" and s["message"].startswith("At home")
    r = client.post("/api/real/run", json={"task": "so100_sort", "group": "release_height", "edit": "lower_release",
                                           "values": {"op:0": 0.04}, "color": "orange", "slow": 3})
    assert r.status_code == 200
    assert client.post("/api/real/home").status_code == 409          # one action at a time
    s = _wait(client)
    assert s["result"]["outcome"] == "success"
    assert s["result"]["release"]["z_cm"] < 6                          # the lower-release edit lets go low
    assert s["network"]["edit"] == "lower_release"


def test_pause_before_release_then_open(client):
    client.post("/api/real/run", json={"task": "so100_sort", "group": None, "edit": None,
                                       "pause_before_release": True})
    s = _wait(client)
    assert s["state"] == "paused" and s["result"]["outcome"] == "paused"
    assert s["result"]["release"]["L"] > 8                             # over the left bin, not at the pick-up spot
    assert client.post("/api/real/open").status_code == 200
    assert _wait(client)["state"] == "idle"


def test_only_sorting_and_valid_options(client):
    assert client.post("/api/real/run", json={"task": "so100_stack"}).status_code == 422
    assert client.post("/api/real/run", json={"task": "so100_sort", "slow": 7}).status_code == 422
    assert client.post("/api/real/run", json={"task": "so100_sort", "color": "green"}).status_code == 422


def test_stop_when_idle_is_harmless(client):
    s = client.post("/api/real/stop").json()
    assert s["state"] == "idle" and not s["busy"]
