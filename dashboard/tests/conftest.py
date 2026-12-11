import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

START = time.time()


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs real episodes and takes minutes (deselect with -m 'not slow')")


import pytest  # noqa: E402


@pytest.fixture
def flip_task(tmp_path, monkeypatch):
    """A tmp run of the sorting task with one saved edit: flip_input on block_is_red (amount 1). Registered under
    paths.TASKS['sort_flip_tmp']; nothing is written under runs/, tasks/ or models/."""
    import shutil

    import yaml

    from dashboard import paths
    from armedit import edit as edit_mod, policy as policy_mod, workflow
    from armedit.task import Task

    src = paths.ROOT / "runs" / "so100_sort"
    run = tmp_path / "run"
    shutil.copytree(src / "bank", run / "bank")
    g = run / "groups" / "flipgrp"
    e = g / "edits" / "flip_red"
    (g / "cards").mkdir(parents=True)
    e.mkdir(parents=True)
    ops = [{"op": "flip_input", "input": "block_is_red", "amount": 1.0, "card": "I.block_is_red"}]
    card = {"id": "I.block_is_red", "kind": "input", "layer": "input", "input": "block_is_red",
            "sensitivity": {"op": "flip_input", "safe_range": [0.0, 0.0], "safe_range_flipped": [0.75, 1.0],
                            "curve": [{"value": 0.0}, {"value": 0.5}, {"value": 1.0}]}}
    (g / "cards" / "I.block_is_red.yaml").write_text(yaml.safe_dump(card), encoding="utf-8")
    (e / "plan.yaml").write_text(yaml.safe_dump({"ops": ops, "cards": ["I.block_is_red"], "why": "swap the bins"}),
                                 encoding="utf-8")
    (e / "request.yaml").write_text(yaml.safe_dump({"request": "put red blocks in the right bin"}), encoding="utf-8")
    (e / "edit_card.yaml").write_text(yaml.safe_dump({"id": "flip_red"}), encoding="utf-8")
    t = Task(paths.ROOT / "tasks" / "so100_sort.py")
    pol = edit_mod.apply(t.load_policy(), workflow.resolve_ops(t, ops, run))[0]
    policy_mod.save_torch(pol, e / "policy_edited.pt")
    name = "sort_flip_tmp"
    monkeypatch.setitem(paths.TASKS, name, {"label": "Sorting (tmp)", "adapter": paths.ROOT / "tasks" / "so100_sort.py",
                                            "run": run, "env": "so100_sort", "agent_run": None})
    return {"task": name, "group": "flipgrp", "edit": "flip_red"}
