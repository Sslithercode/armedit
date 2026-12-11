"""Workspaces, armedit.toml, example runs, and the Task-7 review fixes.

    uv run python -m pytest tests/test_workspace.py -q
"""

import os
import warnings
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "src" / "armedit" / "examples"
LAYOUT = ["saved", "agent_runs", "traces", "calibration", "models", "logs", "tasks", "runs"]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


def test_init_creates_layout(tmp_path):
    from armedit.workspace import init_workspace, toml_loads

    ws = init_workspace(tmp_path / "ws")
    for d in LAYOUT:
        assert (tmp_path / "ws" / d).is_dir(), d
    cfg = toml_loads((tmp_path / "ws" / "armedit.toml").read_text(encoding="utf8"))
    assert cfg["robot"] == "so100" and ws.config["robot"] == "so100"
    assert cfg["hardware"]["robot_id"] == "my_follower" and cfg["hardware"]["camera_index"] == 0
    assert cfg["hardware"]["zones"]["so100_sort"]["block_center_cm"] == [0.0, 20.0]
    assert ws.path("saved") == tmp_path / "ws" / "saved"


def test_init_copies_examples(tmp_path):
    from armedit.workspace import init_workspace

    init_workspace(tmp_path / "ws")
    runs = tmp_path / "ws" / "runs" / "so100"
    assert (runs / "sort/groups/release_height/edits/lower_release/edit_card.yaml").exists()
    assert (runs / "stack/groups/placement/edits/left_1cm/edit_card.yaml").exists()
    assert not list((tmp_path / "ws").rglob("*.sqlite"))
    for bad in ("bank", "heldout", "_retired", "results"):
        assert not list((tmp_path / "ws").rglob(bad)), bad
    init_workspace(tmp_path / "ws2", examples=False)
    assert not any((tmp_path / "ws2" / "runs").iterdir())


def test_reinit_never_overwrites_user_files(tmp_path):
    from armedit.workspace import init_workspace

    ws = tmp_path / "ws"
    init_workspace(ws)
    card = ws / "runs" / "so100" / "sort" / "groups" / "release_height" / "edits" / "lower_release" / "edit_card.yaml"
    stack_card = ws / "runs" / "so100" / "stack" / "groups" / "placement" / "edits" / "left_1cm" / "edit_card.yaml"
    card.write_text("USER EDIT\n", encoding="utf8")
    stack_card.unlink()
    init_workspace(ws)
    assert card.read_text(encoding="utf8") == "USER EDIT\n"
    assert stack_card.exists()  # missing examples are still restored


def test_examples_small_and_no_absolute_paths():
    total = sum(f.stat().st_size for f in EXAMPLES.rglob("*") if f.is_file())
    assert 0 < total < 5_000_000
    for f in EXAMPLES.rglob("*"):
        if f.is_file() and f.suffix in {".yaml", ".json", ".md"}:
            text = f.read_text(encoding="utf8")
            assert ":\\" not in text and "/Users/" not in text and "tasks/so100_" not in text, f


def test_find_workspace_order(tmp_path, monkeypatch):
    from armedit.workspace import find_workspace, init_workspace

    a = init_workspace(tmp_path / "a", examples=False)
    b = init_workspace(tmp_path / "b", examples=False)
    c = init_workspace(tmp_path / "c", examples=False)
    (c.root / "deep" / "er").mkdir(parents=True)
    monkeypatch.chdir(c.root / "deep" / "er")
    assert find_workspace().root == c.root.resolve()
    monkeypatch.setenv("ARMEDIT_WORKSPACE", str(b.root))
    assert find_workspace().root == b.root.resolve()
    assert find_workspace(a.root).root == a.root.resolve()


def test_no_workspace_error(tmp_path, monkeypatch):
    from armedit.workspace import NoWorkspaceError, find_workspace

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    with pytest.raises(NoWorkspaceError) as e:
        find_workspace()
    assert "armedit init" in str(e.value) and "--workspace" in str(e.value)
    assert not (empty / "runs").exists() and not list(empty.iterdir())
    with pytest.raises(NoWorkspaceError):
        find_workspace(empty)


def test_run_dir_key(tmp_path):
    from armedit.workspace import init_workspace

    ws = init_workspace(tmp_path / "ws", examples=False)
    d = ws.run_dir("so100/stack")
    assert d == ws.root / "runs" / "so100" / "stack" and d.is_dir()


def test_workspace_with_spaces(tmp_path):
    from armedit.rollouts import Runner
    from armedit.task import Task
    from armedit.workspace import init_workspace

    ws = init_workspace(tmp_path / "My Robots" / "ws")
    d = ws.run_dir("so100/sort")
    assert d.exists() and " " in str(d)
    r = Runner(Task("so100/sort", ws.root), d, workers=2)
    try:
        res = r.episodes([0, 1])
        assert len(res) == 2 and r._pool is not None
        assert all("outcome" in x for x in res)
    finally:
        r.close()


def test_broken_workspace_task_warns_and_is_skipped(tmp_path):
    from armedit.registry import get_task, tasks

    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "broken.py").write_text("import not_a_real_module_xyz\n")
    (tmp_path / "tasks" / "good.py").write_text(
        "import dataclasses\nfrom armedit.tasks.so100.sort import SORT\n"
        "TASK = dataclasses.replace(SORT, name='good')\n")
    with pytest.warns(UserWarning, match="broken.py"):
        reg = tasks(tmp_path)
    assert "so100/good" in reg and "so100/sort" in reg
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert get_task("so100/good", tmp_path).name == "good"


def test_code_hash_includes_workspace_task_file(tmp_path):
    from armedit.rollouts import code_hash
    from armedit.task import Task

    (tmp_path / "tasks").mkdir()
    f = tmp_path / "tasks" / "mine.py"
    body = ("import dataclasses\nfrom armedit.tasks.so100.sort import SORT\n"
            "TASK = dataclasses.replace(SORT, name='mine')\n")
    f.write_text(body)
    a = code_hash(Task("so100/mine", tmp_path))
    assert a == code_hash(Task("so100/mine", tmp_path))
    f.write_text(body + "# edited\n")
    assert code_hash(Task("so100/mine", tmp_path)) != a
