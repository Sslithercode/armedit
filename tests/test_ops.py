"""The operations layer (armedit.ops): the command table matches the old ae.py parser, run_op returns and
logs, group steps keep their checkpoint gate.

    uv run python -m pytest tests/test_ops.py -q
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "tests" / "fixtures" / "ae_py_2026-12-10.py"     # byte copy of the original research CLI


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


class _Captured(Exception):
    def __init__(self, parser):
        self.parser = parser


def old_parser():
    """The archived ae.py builds its parser inside main() and parses at the end: load the archive by path and
    intercept ArgumentParser.parse_args, so the finished parser is captured and no command runs."""
    assert ARCHIVE.is_file(), f"missing test fixture {ARCHIVE} (byte copy of the old ae.py)"
    spec = importlib.util.spec_from_file_location("ae_archive_2026_12_10", ARCHIVE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def capture(self, *a, **k):
        raise _Captured(self)

    orig = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = capture
    try:
        mod.main()
    except _Captured as c:
        return c.parser
    finally:
        argparse.ArgumentParser.parse_args = orig
    raise AssertionError("ae.py main() never called parse_args")


def _subparsers(ap):
    act = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    helps = {c.dest: c.help for c in act._choices_actions}
    return act.choices, helps


def _options(p):
    out = {}
    for a in p._actions:
        if isinstance(a, argparse._HelpAction):
            continue
        out[a.dest] = {"flags": tuple(a.option_strings), "default": a.default, "required": a.required,
                       "choices": tuple(a.choices) if a.choices else None, "help": a.help or "",
                       "type": a.type, "store_true": isinstance(a, argparse._StoreTrueAction)}
    return out


# params added after the old parser (docs/superpowers/plans/2026-12-11-armedit-method-fixes.md): optional, default
# None (today's behaviour), appended after the old ones
NEW_PARAMS = {"design-unit": ["reuse_scope"], "probe": ["zero_units"],
              # docs/superpowers/plans/2026-12-11-armedit-versioning.md Task 3: a group edit's layer.json
              "edit-undo": ["group"]}
# commands added after the old parser (versioning, Task 3): new names, appended after the old ones
NEW_COMMANDS = ["history", "show", "diff", "enable", "disable", "revert", "checkout", "verify", "merge"]


def test_command_table_matches_old_parser():
    from armedit.ops import COMMANDS

    subs, helps = _subparsers(old_parser())
    assert list(COMMANDS) == list(subs) + NEW_COMMANDS
    for name, p in subs.items():
        cmd = COMMANDS[name]
        assert cmd.help == helps[name], name
        old = _options(p)
        assert old.pop("task")["flags"] == ("--task",) and old.pop("run")["flags"] == ("--run",)
        new = NEW_PARAMS.get(name, [])
        assert [x.name for x in cmd.params] == list(old) + new, name
        for prm in cmd.params:
            if prm.name in new:
                assert not prm.required and prm.default is None and not prm.flag, (name, prm.name)
                continue
            o = old[prm.name]
            where = f"{name} --{prm.name}"
            assert o["flags"] == ("--" + prm.name.replace("_", "-"),), where
            assert prm.flag == o["store_true"], where
            assert prm.required == o["required"], where
            assert prm.default == o["default"], where
            assert prm.choices == o["choices"], where
            assert prm.help == o["help"], where
            assert prm.type is (bool if o["store_true"] else (o["type"] or str)), where
        assert cmd.group == any(x.name == "group" and x.required for x in cmd.params), name


def test_run_op_returns_and_logs(tmp_path):
    from armedit.ops import run_op
    from armedit.workspace import init_workspace

    ws = init_workspace(tmp_path / "ws")
    rd = ws.run_dir("so100/sort")
    log = rd / "log.jsonl"
    before = len(log.read_text().splitlines()) if log.exists() else 0
    out = run_op("rulebook", "so100/sort", ws, show=True)
    assert isinstance(out, dict) and out["rules"] == 0 and out["list"] == []
    lines = log.read_text().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    assert rec["command"] == "rulebook" and "armedit_version" in rec
    saved = json.loads((rd / "results" / "rulebook.json").read_text())
    assert saved.pop("armedit_version")
    # the version the command ran on: in the results file and the log line, not in the returned result
    assert saved.pop("version") == rec["version"] and rec["version"].startswith("v-") and "version" not in out
    assert saved == out


def test_legacy_parser_has_the_old_subcommands():
    from armedit.cli.main import build_legacy_parser

    assert list(_subparsers(build_legacy_parser())[0]) == list(_subparsers(old_parser())[0]) + NEW_COMMANDS


def test_run_op_resolves_workspace_paths_without_chdir(tmp_path, monkeypatch):
    """The example plan.yaml names its direction file workspace-relative (runs/so100/sort/...): run_op in workspace
    mode resolves it against the workspace root from any current folder, and never changes the current folder."""
    from armedit.ops import run_op
    from armedit.workspace import init_workspace

    ws = init_workspace(tmp_path / "ws")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    seen = []
    real_chdir = os.chdir
    monkeypatch.setattr(os, "chdir", lambda p: (seen.append(p), real_chdir(p)))
    out = run_op("plan-check", "so100/sort", ws, group="release_height", name="lower_release", approved_by="assumed")
    assert out["passed"], out
    assert os.getcwd() == str(elsewhere) and seen == []


def test_run_op_rejects_unknown_params(tmp_path):
    from armedit.ops import run_op
    from armedit.workspace import init_workspace

    ws = init_workspace(tmp_path / "ws", examples=False)
    with pytest.raises(TypeError, match="nope"):
        run_op("rulebook", "so100/sort", ws, nope=1)
    with pytest.raises(TypeError, match="unit"):
        run_op("profile", "so100/sort", ws)          # --unit is required
    with pytest.raises(KeyError, match="no-such"):
        run_op("no-such", "so100/sort", ws)


def _fresh_group(ws):
    src = ws.run_dir("so100/sort") / "groups" / "release_height" / "group.yaml"
    g = ws.run_dir("so100/sort") / "groups" / "fresh"
    g.mkdir(parents=True)
    shutil.copy(src, g / "group.yaml")
    return g


def test_group_step_refuses_before_prerequisite(tmp_path):
    from armedit.ops import OpRefused, run_op
    from armedit.workspace import init_workspace

    ws = init_workspace(tmp_path / "ws")
    g = _fresh_group(ws)
    rd = ws.run_dir("so100/sort")

    want = {"refused": True, "missing_checkpoints": ["2b_subsets"],
            "what_they_are": {"2b_subsets": "split into subsets (subsets)"},
            "how": "pass them first, or re-run with --force-reason '<why>' (logged to decisions.md)"}
    # today's refusal, from the old ae.py (test fixture) on the same run folder
    assert ARCHIVE.is_file(), f"missing test fixture {ARCHIVE}"
    old = subprocess.run([sys.executable, str(ARCHIVE), "sensitivity", "--task", "so100/sort", "--run", str(rd),
                          "--group", "fresh", "--cand", "L2.n5"], capture_output=True, text=True, cwd=ROOT)
    assert old.returncode == 1, old.stderr
    assert json.loads(old.stderr.strip().splitlines()[-1]) == want

    with pytest.raises(OpRefused) as e:
        run_op("sensitivity", "so100/sort", ws, group="fresh", cand="L2.n5")
    assert isinstance(e.value, SystemExit)
    assert json.loads(e.value.code) == want
    assert e.value.result == want
    assert not (g / "decisions.md").exists()

    # forced: the gate lets it through (it then stops at the next missing input, candidates.json) and logs why
    with pytest.raises(SystemExit) as e:
        run_op("sensitivity", "so100/sort", ws, group="fresh", cand="L2.n5", force_reason="unit test")
    assert "localize" in str(e.value.code)
    assert "forced past unpassed checkpoint(s) ['2b_subsets']: unit test" in (g / "decisions.md").read_text()


def test_versioned_yaml_files(tmp_path):
    """edit_card.yaml, plan.yaml and status.yaml carry schema_version 1 and armedit_version; other files don't."""
    import yaml

    from armedit import __version__
    from armedit import behavior as B

    B.record(tmp_path, "1_group", True, {}, "next")
    st = yaml.safe_load((tmp_path / "status.yaml").read_text())
    assert st["schema_version"] == 1 and st["armedit_version"] == __version__
    assert st["checkpoints"]["1_group"]["passed"] is True
    B.record(tmp_path, "2_localize", False, {}, "again")          # re-read and re-written: still one stamp
    st = yaml.safe_load((tmp_path / "status.yaml").read_text())
    assert st["schema_version"] == 1 and set(st["checkpoints"]) == {"1_group", "2_localize"}
    for name in ("edit_card.yaml", "plan.yaml"):
        B.write_yaml(tmp_path / name, {"passed": True})
        d = yaml.safe_load((tmp_path / name).read_text())
        assert d == {"schema_version": 1, "armedit_version": __version__, "passed": True}
    B.write_yaml(tmp_path / "group.yaml", {"name": "g"})
    assert yaml.safe_load((tmp_path / "group.yaml").read_text()) == {"name": "g"}


def test_file_vectors_resolve_against_base(tmp_path, monkeypatch):
    """Stored relative `file` paths: against `base` when given, else against the current folder (as before)."""
    import numpy as np

    from armedit import edit, workflow
    from armedit.task import Task

    task = Task("so100/sort")
    pol = task.load_policy()
    n = pol.layers[0].in_features
    (tmp_path / "base" / "d").mkdir(parents=True)
    (tmp_path / "base" / "d" / "v.json").write_text(json.dumps({"layer": "input", "vector": [1.0] + [0.0] * (n - 1)}))
    shift = {"op": "shift", "layer": "input", "vector": {"file": "d/v.json"}, "amount": 0.1}
    add = {"op": "add_unit", "name": "u", "layer": "L1", "detector": {"terms": {"n0": 1.0}},
           "action": {"shift": {"vector": {"file": "d/v.json"}}}}
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        workflow.resolve_ops(task, [shift])
    assert workflow.resolve_ops(task, [shift], base=tmp_path / "base")[0]["vector"][0] == 1.0
    assert edit.dense_vector(pol, shift, base=tmp_path / "base")[0] == 1.0
    with pytest.raises(SystemExit, match="layer 'input'"):      # read from base, then its layer checked
        workflow.resolve_add_unit(task, add, base=tmp_path / "base")
    monkeypatch.chdir(tmp_path / "base")                         # no base: today's current-folder behaviour
    assert workflow.resolve_ops(task, [shift])[0]["vector"][0] == 1.0
    assert np.asarray(edit.dense_vector(pol, shift))[0] == 1.0
    absolute = {**shift, "vector": {"file": str(tmp_path / "base" / "d" / "v.json")}}
    assert workflow.resolve_ops(task, [absolute], base=tmp_path / "nowhere")[0]["vector"][0] == 1.0


@pytest.mark.parametrize("mode", ["workspace", "legacy"])
def test_probe_save_direction_file_path(tmp_path, monkeypatch, mode):
    """probe --save stores the card's direction_file relative to the workspace root in a workspace (so a workspace
    can be moved or shared); without one (explicit --run, the compatibility path) it stays absolute as before."""
    import numpy as np
    import yaml

    from armedit import analysis, bank
    from armedit.edit import at_base
    from armedit.ops import run_op
    from armedit.workspace import init_workspace

    fake = {"layer": "L1", "used_beyond_random": True, "probe": 0.9, "metric": "r2", "best_single_neuron": "n0",
            "best_single_score": 0.5, "stored_as_direction": True, "remove_direction_score": 0.1,
            "remove_random_direction_score": 0.8, "null_kind": "random", "states": 10,
            "direction_spec": {"layer": "L1", "vector": [1.0, 0.0]},
            "shift_vector": {"layer": "L1", "vector_all": [0.2, 0.1], "r2": [0.95, 0.5], "vector": [0.2, 0.0]}}
    monkeypatch.setattr(analysis, "probe", lambda *a, **k: json.loads(json.dumps(fake)))
    monkeypatch.setattr(bank, "load", lambda *a, **k: {"obs": np.zeros((4, 23), dtype=np.float32)})
    kw = dict(variable="red_x", layer="L1", group="placement", member="m", cand="D.L1.test_x", save=True)
    if mode == "workspace":
        ws = init_workspace(tmp_path / "ws", examples=False)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        out = run_op("probe", "so100/sort", ws, **kw)
        root = ws.root
    else:
        monkeypatch.chdir(tmp_path)
        out = run_op("probe", "so100/sort", None, run="runs/so100_sort", **kw)
        root = None
    card = yaml.safe_load(Path(out["saved_card"]).read_text())
    df = card["direction_file"]
    if mode == "workspace":
        assert df == "runs/so100/sort/groups/placement/directions/D.L1.test_x.json"
    else:
        assert Path(df).is_absolute()
    assert json.loads(at_base(df, root).read_text())["vector"] == [0.2, 0.0]
