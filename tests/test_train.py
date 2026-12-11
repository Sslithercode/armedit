"""Training (armedit train) and new tasks (armedit new-task).

    uv run python -m pytest tests/test_train.py -q
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).resolve().parent / "golden"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


def _sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def test_train_small_run(tmp_path):
    from armedit.policy import describe, load_torch
    from armedit.tasks.so100.sort import SORT
    from armedit.train.bc import train_bc

    ev = train_bc(SORT, tmp_path / "m.pt", episodes=20, epochs=2, workers=1, eval_episodes=2)
    assert (tmp_path / "m.pt").is_file() and (tmp_path / "m.json").is_file()
    assert describe(load_torch(tmp_path / "m.pt"))["layers"] == [23, 256, 256, 6]
    assert ev["n"] == 2 and 0.0 <= ev["success"] <= 1.0
    assert json.loads((tmp_path / "m.json").read_text())["task"] == "so100/sort"


def test_train_matches_old_on_small_run():
    """The new collection reproduces the dataset recorded from the old trainer, arm/train_bc.py (legacy; tests/golden)."""
    from armedit.train.bc import collect_dataset

    g = json.loads((GOLDEN / "train_dataset_sort.json").read_text())
    X, Y, demo = collect_dataset("so100/sort", None, g["episodes"], 0.4, seed=g["seed_base"], workers=1)
    assert list(X.shape) == g["X_shape"] and list(Y.shape) == g["Y_shape"]
    assert _sha1(X) == g["X_sha1"] and _sha1(Y) == g["Y_sha1"]
    assert dict(demo) == g["demo_outcomes"]


def test_new_task_registers(tmp_path, capsys):
    from armedit.cli.main import main
    from armedit.registry import tasks

    ws = tmp_path / "ws"
    assert main(["init", str(ws), "--no-examples"]) == 0
    assert main(["new-task", "demo", "--workspace", str(ws)]) == 0
    path = ws / "tasks" / "demo.py"
    text = path.read_text(encoding="utf8")
    assert "so100/demo" in tasks(ws)
    assert "sys.path" not in text and "armedit_v001" not in text
    for line in text.splitlines():
        if line.startswith(("import ", "from ")):
            assert line.split()[1].split(".")[0] in ("__future__", "numpy", "armedit"), line
    with pytest.raises(SystemExit, match="already exists"):
        main(["new-task", "demo", "--workspace", str(ws)])
    assert path.read_text(encoding="utf8") == text
    with pytest.raises(SystemExit, match="built-in"):
        main(["new-task", "sort", "--workspace", str(ws)])
    assert not (ws / "tasks" / "sort.py").exists()


def test_new_task_runs_and_trains(tmp_path):
    from armedit.cli.main import main
    from armedit.task import Task
    from armedit.train.bc import train_bc

    ws = tmp_path / "ws"
    main(["init", str(ws), "--no-examples"])
    main(["new-task", "demo", "--workspace", str(ws)])
    t = Task("so100/demo", workspace=ws)
    env = t.spec.make_env()
    o, _ = env.reset(seed=0)
    assert o.shape == (len(t.spec.inputs),)
    ex = t.spec.make_expert()
    done, info = False, {}
    while not done:
        o, _, term, trunc, info = env.step(ex.act(o))
        done = term or trunc
    assert info["outcome"] == "success"
    ev = train_bc(t.spec, ws / "models" / "so100_demo_bc.pt", episodes=3, epochs=1, workers=1, eval_episodes=1,
                  workspace=ws)
    assert ev["n"] == 1 and (ws / "models" / "so100_demo_bc.pt").is_file()


def test_train_refuses_package_dir(tmp_path):
    import armedit
    from armedit.cli.main import main
    from armedit.tasks.so100.sort import SORT
    from armedit.train.bc import train_bc

    pkg = Path(armedit.__file__).parent
    with pytest.raises(ValueError, match="inside the installed armedit package"):
        train_bc(SORT, pkg / "models" / "x.pt", episodes=1, epochs=1, workers=1)
    assert not (pkg / "models" / "x.pt").exists()
    ws = tmp_path / "ws"
    main(["init", str(ws), "--no-examples"])
    with pytest.raises(SystemExit, match="inside the installed armedit package"):
        main(["train", "so100/sort", "--workspace", str(ws), "--out", str(pkg / "tasks" / "x.pt")])


@pytest.mark.parametrize("name", ["class", "import", "nul", "con", "com1", "lpt9", "aux", "prn"])
def test_new_task_rejects_keywords_and_reserved_names(tmp_path, name):
    from armedit.tasks.template import write_task

    with pytest.raises(ValueError, match="keyword or a reserved"):
        write_task(tmp_path, name)
    assert not (tmp_path / "tasks" / f"{name}.py").exists()


def test_new_task_train_then_use_policy(tmp_path):
    """The documented flow: new-task, train (default output), then a command loads the trained policy from the
    workspace models/ folder (not from the package)."""
    from armedit.cli.main import main
    from armedit.policy import describe, load_torch
    from armedit.task import Task

    ws = tmp_path / "ws"
    main(["init", str(ws), "--no-examples"])
    main(["new-task", "demo", "--workspace", str(ws)])
    with pytest.raises(FileNotFoundError, match="armedit train so100/demo"):
        Task("so100/demo", workspace=ws).load_policy()
    assert main(["train", "so100/demo", "--workspace", str(ws), "--episodes", "3", "--epochs", "1", "--workers", "1",
                 "--eval", "1", "--hidden", "16"]) == 0
    trained = ws / "models" / "so100_demo_bc.pt"
    assert trained.is_file()
    pol = Task("so100/demo", workspace=ws).load_policy()
    assert describe(pol) == describe(load_torch(trained))
    assert describe(pol)["layers"][1] == 16
    sort = Task("so100/sort", workspace=ws).load_policy()       # built-in tasks still load from the package
    assert describe(sort)["layers"] == [23, 256, 256, 6]
