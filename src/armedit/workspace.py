"""Workspaces: the folder where a user's runs, saved edits, traces, calibration and own tasks live.

A workspace is any folder holding an `armedit.toml`. `armedit init` creates one; every command finds it from
`--workspace`, `$ARMEDIT_WORKSPACE`, or the nearest `armedit.toml` above the current folder."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

try:
    import tomllib
except ImportError:       # Python 3.10
    import tomli as tomllib

CONFIG_NAME = "armedit.toml"
ENV_VAR = "ARMEDIT_WORKSPACE"
FOLDERS = ("saved", "agent_runs", "traces", "calibration", "models", "logs", "tasks", "runs")

# Defaults copied from the original research code's real-arm runner: its robot id, its block-position default
# (0, 20) cm, camera 0 is the first camera (the research code had no camera setting).
TEMPLATE = '''robot = "{robot}"

[hardware]
port = ""            # e.g. "COM4" or "/dev/ttyACM0"
robot_id = "my_follower"
camera_index = 0     # `armedit hardware cameras` shows what each one sees

[hardware.zones.so100_sort]
block_center_cm = [0.0, 20.0]   # mat cm: left, forward of the shoulder axis (today's taped zone)
'''


class NoWorkspaceError(RuntimeError):
    pass


def toml_loads(text: str) -> dict:
    return tomllib.loads(text)


@dataclass
class Workspace:
    root: Path
    config: dict

    def run_dir(self, task_key: str) -> Path:
        robot, _, task = task_key.partition("/")
        d = self.root / "runs" / robot / task
        d.mkdir(parents=True, exist_ok=True)
        return d

    def path(self, name: str) -> Path:
        if name not in FOLDERS:
            raise KeyError(f"unknown workspace folder {name!r}; known: {', '.join(FOLDERS)}")
        return self.root / name


def _load(root: Path) -> Workspace:
    root = Path(root).resolve()
    return Workspace(root, toml_loads((root / CONFIG_NAME).read_text(encoding="utf8")))


def _copy_if_missing(src: str, dst: str) -> None:
    # Never overwrite: a re-run of `armedit init` must not clobber user-edited cards, rulebooks or weights.
    if not os.path.exists(dst):
        shutil.copy2(src, dst)


def init_workspace(root: Path, robot: str = "so100", examples: bool = True) -> Workspace:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for d in FOLDERS:
        (root / d).mkdir(exist_ok=True)
    cfg = root / CONFIG_NAME
    if not cfg.exists():
        cfg.write_text(TEMPLATE.format(robot=robot), encoding="utf8")
    if examples:
        with as_file(files("armedit").joinpath("examples", "runs")) as src:
            if Path(src).is_dir():
                shutil.copytree(src, root / "runs", dirs_exist_ok=True, copy_function=_copy_if_missing,
                                ignore=shutil.ignore_patterns("__pycache__"))
    return _load(root)


def find_workspace(explicit: Path | None = None) -> Workspace:
    if explicit is not None:
        if not (Path(explicit) / CONFIG_NAME).is_file():
            raise NoWorkspaceError(f"{explicit} has no {CONFIG_NAME}; run `armedit init {explicit}` to create a workspace there")
        return _load(Path(explicit))
    env = os.environ.get(ENV_VAR)
    if env:
        if not (Path(env) / CONFIG_NAME).is_file():
            raise NoWorkspaceError(f"${ENV_VAR}={env} has no {CONFIG_NAME}; run `armedit init {env}` or fix the variable")
        return _load(Path(env))
    here = Path.cwd().resolve()
    for d in (here, *here.parents):
        if (d / CONFIG_NAME).is_file():
            return _load(d)
    raise NoWorkspaceError(
        f"no armedit workspace found (no {CONFIG_NAME} in {here} or any parent folder). "
        f"Run `armedit init <folder>` to create one, or pass `--workspace <folder>` / set ${ENV_VAR}.")
