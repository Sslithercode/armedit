"""Registry, tasks by name, versioned cache key.

    uv run python -m pytest tests/test_registry.py -q
"""

import dataclasses
import hashlib
import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).resolve().parent / "golden"
REPO = Path(__file__).resolve().parents[1]


def _golden(seed=0):
    g = np.load(GOLDEN / "episodes_so100_sort.npz")
    return str(g[f"outcome_{seed}"]), float(g[f"return_{seed}"])


def test_builtin_tasks_listed():
    from armedit.registry import get_robot, robots, tasks

    assert set(tasks()) == {"so100/sort", "so100/stack", "so100/transport"}
    assert "so100" in robots() and get_robot("so100").name == robots()["so100"].name
    with pytest.raises(KeyError, match="so100"):
        get_robot("nope")


def test_unknown_task_lists_names():
    from armedit.registry import get_task

    with pytest.raises(KeyError) as e:
        get_task("so100/sorting")
    assert "so100/sort" in str(e.value)


def test_workspace_task_discovered(tmp_path):
    from armedit.registry import get_task, tasks

    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "mytask.py").write_text(
        "import dataclasses\nfrom armedit.tasks.so100.sort import SORT\n"
        "TASK = dataclasses.replace(SORT, name='mytask')\n")
    assert "so100/mytask" in tasks(tmp_path) and "so100/mytask" not in tasks()
    assert get_task("so100/mytask", tmp_path).name == "mytask"


def test_workspace_classic_adapter_registers_as_custom(tmp_path):
    from armedit.registry import tasks
    from armedit.task import Task

    (tmp_path / "tasks").mkdir()
    src = (REPO / "tasks" / "so100_sort.py").read_text().replace('NAME = "so100_sort"', 'NAME = "classic"')
    (tmp_path / "tasks" / "classic.py").write_text(src)
    reg = tasks(tmp_path)
    assert "custom/classic" in reg
    t = Task("custom/classic", tmp_path)
    assert t.name == "custom/classic" and t.load_policy() is not None


def test_builtin_wins_over_workspace_duplicate(tmp_path):
    from armedit.registry import get_task
    from armedit.tasks.so100.sort import SORT

    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "dup.py").write_text(
        "import dataclasses\nfrom armedit.tasks.so100.sort import SORT\n"
        "TASK = dataclasses.replace(SORT, description='impostor')\n")
    with pytest.warns(UserWarning, match="dup.py"):
        got = get_task("so100/sort", tmp_path)
    assert got is SORT and got.description != "impostor"


def test_taskspec_hashable():
    from armedit.tasks.so100.sort import SORT
    from armedit.tasks.so100.stack import STACK

    d = {SORT: 1, STACK: 2}
    assert d[SORT] == 1 and len({SORT, STACK, SORT}) == 2
    assert hash(dataclasses.replace(SORT, name="x")) != hash(SORT) or dataclasses.replace(SORT, name="x") is not SORT


def test_task_from_name_runs_episode():
    from armedit.rollouts import run_episode
    from armedit.task import Task, run_dir

    t = Task("so100/sort")
    assert t.name == "so100/sort" and t.ref == "so100/sort" and t.path is None
    out = run_episode(t, t.load_policy(), 0)
    outcome, ret = _golden(0)
    assert out["outcome"] == outcome and out["return"] == ret
    assert Path(run_dir.__code__.co_filename).exists()


def test_task_from_spec_and_missing_outcome_fallback():
    from armedit.task import Task
    from armedit.tasks.so100.sort import SORT

    t = Task(dataclasses.replace(SORT, outcome=None))
    assert t.ref == "so100/sort"
    assert t.outcome(0.0, False, True, {}) == "timeout" and t.outcome(1.0, True, False, {}) == "terminated"


def test_run_dir_uses_robot_task(tmp_path):
    from armedit.task import Task, run_dir

    assert run_dir(Task("so100/sort"), tmp_path / "x").parent == tmp_path
    import os
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert run_dir(Task("so100/stack")) == tmp_path / "runs" / "so100" / "stack"
    finally:
        os.chdir(cwd)


def test_shim_adapter_matches_registry():
    from armedit.rollouts import run_episode
    from armedit.task import Task

    t = Task(REPO / "tasks" / "so100_sort.py")
    assert t.name == "so100_sort" and t.ref == str((REPO / "tasks" / "so100_sort.py").resolve())
    assert t.seeds["val_rollouts"] == range(100, 160)
    out = run_episode(t, t.load_policy(), 0)
    assert (out["outcome"], out["return"]) == _golden(0)


def test_cache_key_includes_versions(monkeypatch):
    import torch

    from armedit.rollouts import code_hash
    from armedit.task import Task

    t = Task("so100/sort")
    a = code_hash(t)
    assert a == code_hash(t)
    monkeypatch.setattr(torch, "__version__", "0.0.0-test")
    assert code_hash(t) != a
    monkeypatch.undo()
    shim = Task(REPO / "tasks" / "so100_sort.py")
    b = code_hash(shim)
    monkeypatch.setattr(np, "__version__", "0.0.0-test")
    assert code_hash(shim) != b


def _old_code_hash(task):
    """The pre-registry cache key: adapter bytes + episode modules + project modules, no versions."""
    import armedit.rollouts as r
    h = hashlib.sha1(task.path.read_bytes())
    here = Path(r.__file__).resolve().parent
    for p in sorted({here / f for f in r._EPISODE_CODE}):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def test_old_cache_not_reused(tmp_path):
    from armedit.interventions import key
    from armedit.rollouts import Runner
    from armedit.task import Task, policy_hash

    t = Task(REPO / "tasks" / "so100_sort.py")
    pol = t.load_policy()
    old_key = f"{policy_hash(pol)}|{_old_code_hash(t)}|{key(None)}|{key(None)}|0"
    db = sqlite3.connect(str(tmp_path / "cache.sqlite"))
    db.execute("CREATE TABLE ep (k TEXT PRIMARY KEY, v TEXT)")
    db.execute("INSERT INTO ep VALUES (?, ?)", (old_key, json.dumps({"seed": 0, "return": 999.0, "outcome": "stale"})))
    db.commit()
    db.close()
    r = Runner(t, tmp_path, workers=1)
    assert r._key(0, None, None) != old_key
    out = r.episodes([0])[0]
    outcome, ret = _golden(0)
    assert out["outcome"] == outcome and out["return"] == ret
    r.close()


@pytest.mark.parametrize("source", ["so100/sort", "adapter"])
def test_pool_workers_rebuild_from_ref(source, tmp_path):
    from armedit.rollouts import Runner
    from armedit.task import Task

    t = Task("so100/sort" if source != "adapter" else REPO / "tasks" / "so100_sort.py")
    r = Runner(t, tmp_path, workers=2)
    try:
        res = r.episodes([0, 1])
        outcome, ret = _golden(0)
        assert (res[0]["outcome"], res[0]["return"]) == (outcome, ret)
        assert r._pool is not None
    finally:
        r.close()


@pytest.mark.parametrize("n", ["sort", "stack", "transport"])
def test_shim_literals_match_package(n):
    import ast

    from armedit.registry import get_task

    src = (REPO / "tasks" / f"so100_{n}.py").read_text(encoding="utf-8")
    lit = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "DESCRIPTION":
            lit["DESCRIPTION"] = ast.literal_eval(node.value)
    assert lit["DESCRIPTION"] == get_task(f"so100/{n}").description


def test_workspace_task_with_dataclass(tmp_path):
    """A workspace task file may define dataclasses (with postponed annotations): it is importable as a module."""
    import sys

    from armedit.registry import tasks

    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "dc.py").write_text(
        "from __future__ import annotations\nimport dataclasses\nfrom dataclasses import dataclass\n"
        "from armedit.tasks.so100.sort import SORT\n\n"
        "@dataclass\nclass Settings:\n    lift: float = 0.1\n\n"
        "TASK = dataclasses.replace(SORT, name='dc', description=f'lift {Settings().lift}')\n")
    (tmp_path / "tasks" / "broken.py").write_text("raise RuntimeError('boom')\n")
    before = set(sys.modules)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        reg = tasks(tmp_path)
    assert "so100/dc" in reg and reg["so100/dc"].description == "lift 0.1"
    assert [str(x.message) for x in w if "dc.py" in str(x.message)] == []
    assert not [m for m in set(sys.modules) - before if "broken" in m]      # a failed import leaves nothing behind
