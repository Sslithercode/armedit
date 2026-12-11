"""The `armedit` CLI and the compatibility entry point (legacy_main: the original research CLI's arguments).

    uv run python -m pytest tests/test_cli.py -q
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLASSIC = ROOT / "tests" / "fixtures" / "classic_so100_sort.py"      # a classic adapter file (NAME "so100_sort")


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


def test_cli_lists_tasks(capsys):
    from armedit.cli.main import main

    assert main(["tasks"]) == 0
    out = capsys.readouterr().out.split()
    for k in ("so100/sort", "so100/stack", "so100/transport"):
        assert k in out


def test_cli_init_and_command(tmp_path, capsys):
    from armedit.cli.main import main

    assert main(["init", str(tmp_path / "ws")]) == 0
    assert (tmp_path / "ws" / "armedit.toml").is_file()
    capsys.readouterr()
    assert main(["rulebook", "--task", "so100/sort", "--workspace", str(tmp_path / "ws"), "--show"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rules"] == 0
    assert (tmp_path / "ws" / "runs" / "so100" / "sort" / "results" / "rulebook.json").exists()


def test_cli_command_help_is_generated(capsys):
    from armedit.cli.main import main

    with pytest.raises(SystemExit) as e:
        main(["edit-check", "--help"])
    assert e.value.code == 0
    h = capsys.readouterr().out
    for flag in ("--task", "--workspace", "--group", "--force-reason", "--goal", "--random"):
        assert flag in h


def test_cli_without_workspace_says_how(tmp_path, capsys):
    from armedit.cli.main import main

    with pytest.raises(SystemExit) as e:
        main(["rulebook", "--task", "so100/sort"])
    assert "armedit init" in str(e.value.code)


def test_legacy_ae_args(tmp_path, monkeypatch, capsys):
    """The original research CLI's arguments: an adapter path and an explicit --run (relative to the current folder)."""
    from armedit.cli.main import legacy_context
    from armedit.cli.main import legacy_main
    from armedit.registry import get_task

    ctx = legacy_context(str(CLASSIC), None, None)
    sort = get_task("so100/sort")
    assert ctx["task"].actions == list(sort.actions) and ctx["task"].description == sort.description
    assert ctx["key"] == "so100/sort"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["armedit-compat", "rulebook", "--task", str(CLASSIC),
                                      "--run", "runs/so100_sort", "--show"])
    legacy_main()
    out = json.loads(capsys.readouterr().out)
    assert out["rules"] == 0
    assert (tmp_path / "runs" / "so100_sort" / "results" / "rulebook.json").exists()
    rec = json.loads((tmp_path / "runs" / "so100_sort" / "log.jsonl").read_text().splitlines()[-1])
    assert rec["args"][0] == "rulebook" and rec["command"] == "rulebook"


def test_legacy_without_run_uses_workspace(tmp_path, monkeypatch, capsys):
    from armedit.cli.main import legacy_main
    from armedit.workspace import init_workspace

    init_workspace(tmp_path / "ws", examples=False)
    monkeypatch.setenv("ARMEDIT_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(sys, "argv", ["armedit-compat", "rulebook", "--task", str(CLASSIC)])
    legacy_main()
    assert (tmp_path / "ws" / "runs" / "so100" / "sort" / "results" / "rulebook.json").exists()


def test_cli_subprocess_refusal(tmp_path):
    """The `armedit` CLI as a process, run from a folder outside the workspace (it needs only the installed
    package): a checkpoint refusal exits 1 with the refusal JSON on stderr."""
    from armedit.workspace import init_workspace

    ws = init_workspace(tmp_path / "ws", examples=False)
    run = ws.run_dir("so100/sort")
    (run / "groups" / "g").mkdir(parents=True)
    src = ROOT / "src" / "armedit" / "examples" / "runs" / "so100" / "sort" / "groups" / "release_height" / "group.yaml"
    (run / "groups" / "g" / "group.yaml").write_text(src.read_text())
    p = subprocess.run([sys.executable, "-m", "armedit.cli.main", "subsets", "--task", "so100/sort",
                        "--workspace", str(ws.root), "--group", "g"], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 1, p.stderr
    err = json.loads(p.stderr.strip().splitlines()[-1])
    assert err["refused"] and err["missing_checkpoints"] == ["2_localize"]


@pytest.mark.parametrize("entry", ["main", "legacy_main", "train"])
def test_cli_unknown_task_is_a_clean_error(tmp_path, monkeypatch, entry):
    """A typo in a task name exits with one line that lists the registered names, not a traceback."""
    from armedit.cli.main import legacy_main, main

    ws = tmp_path / "ws"
    main(["init", str(ws), "--no-examples"])
    with pytest.raises(SystemExit) as e:
        if entry == "main":
            main(["rulebook", "--task", "so100/sorting", "--workspace", str(ws), "--show"])
        elif entry == "train":
            main(["train", "so100/sorting", "--workspace", str(ws)])
        else:
            monkeypatch.chdir(ws)
            legacy_main(["rulebook", "--task", "so100/sorting", "--show"])
    msg = e.value.code
    assert isinstance(msg, str) and "\n" not in msg, msg
    assert msg.startswith("unknown task 'so100/sorting'") and "so100/sort" in msg.split("registered:")[1]
