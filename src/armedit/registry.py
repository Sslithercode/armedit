"""Registry: robots and tasks by name. Built-ins come from the `armedit.robots` / `armedit.tasks` entry-point
groups; a workspace adds `<workspace>/tasks/*.py` (a module-level `TASK: TaskSpec`, or a classic adapter file)."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import warnings
from importlib.metadata import entry_points
from pathlib import Path

from armedit.tasks.base import TaskSpec


class UnknownTaskError(KeyError):
    """No task is registered under this name; the message lists the registered names."""


def robots() -> dict:
    return {ep.name: ep.load() for ep in entry_points(group="armedit.robots")}


def get_robot(name: str):
    reg = robots()
    if name not in reg:
        raise KeyError(f"unknown robot {name!r}; registered: {', '.join(sorted(reg))}")
    return reg[name]


def _builtin_tasks() -> dict[str, TaskSpec]:
    return {ep.name: ep.load() for ep in entry_points(group="armedit.tasks")}


def _from_adapter(mod, path: Path) -> TaskSpec | None:
    """A classic adapter file as a TaskSpec under robot `custom` (None if its NAME has a '/')."""
    from armedit.task import _seeds
    name = mod.NAME
    if "/" in name:
        return None
    return TaskSpec(robot="custom", name=name, description=mod.DESCRIPTION, make_env=mod.make_env, make_expert=None,
                    inputs=tuple(getattr(mod, "INPUTS", ())), actions=tuple(mod.ACTIONS), variables=dict(mod.VARIABLES),
                    metrics=dict(getattr(mod, "METRICS", {})), outcome=getattr(mod, "outcome", None),
                    success_return=getattr(mod, "SUCCESS_RETURN", None), seeds=_seeds(getattr(mod, "SEEDS", {})),
                    default_model="", policy_loader=mod.load_policy)


def _workspace_tasks(workspace: Path) -> list[tuple[Path, TaskSpec]]:
    out = []
    for f in sorted((Path(workspace) / "tasks").glob("*.py")):
        try:
            # registered in sys.modules while it runs (dataclasses and typing look the module up there), under a
            # private name unique to the file's path
            mod_name = f"_armedit_ws_task_{f.stem}_{hashlib.sha1(str(f.resolve()).encode()).hexdigest()[:10]}"
            spec = importlib.util.spec_from_file_location(mod_name, f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(mod_name, None)
                raise
        except Exception as e:     # one broken task file must not hide every other task
            warnings.warn(f"{f}: could not be imported ({type(e).__name__}: {e}); skipping this file", stacklevel=3)
            continue
        t = getattr(mod, "TASK", None)
        if not isinstance(t, TaskSpec) and hasattr(mod, "NAME") and hasattr(mod, "make_env"):
            t = _from_adapter(mod, f)
        if isinstance(t, TaskSpec):
            out.append((f, t))
    return out


def tasks_with_sources(workspace: Path | None = None) -> tuple[dict[str, TaskSpec], dict[str, Path]]:
    """The task registry plus {key: source file} for the tasks that came from a workspace task file."""
    reg, src = _builtin_tasks(), {}
    if workspace is not None:
        for f, t in _workspace_tasks(workspace):
            if t.key in reg:
                warnings.warn(f"{f}: task {t.key!r} is already registered; ignoring this file", stacklevel=3)
            else:
                reg[t.key] = t
                src[t.key] = f
    return reg, src


def tasks(workspace: Path | None = None) -> dict[str, TaskSpec]:
    return tasks_with_sources(workspace)[0]


def get_task_with_source(name: str, workspace: Path | None = None) -> tuple[TaskSpec, Path | None]:
    reg, src = tasks_with_sources(workspace)
    if name not in reg:
        raise UnknownTaskError(f"unknown task {name!r}; registered: {', '.join(sorted(reg))}")
    return reg[name], src.get(name)


def get_task(name: str, workspace: Path | None = None) -> TaskSpec:
    return get_task_with_source(name, workspace)[0]
