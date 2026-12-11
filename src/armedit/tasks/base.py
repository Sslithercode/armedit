"""TaskSpec: everything task-specific the tools need, in one frozen record (the packaged successor of
the old task-adapter files; see armedit.task for the adapter protocol it mirrors)."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path
from typing import Callable

import gymnasium as gym

from armedit.envs.base import Expert


@dataclass(frozen=True, eq=False)   # eq=False: identity hash, so a spec (dict fields) can be a dict key / set member
class TaskSpec:
    robot: str
    name: str
    description: str
    make_env: Callable[[], gym.Env]
    make_expert: Callable[[], Expert] | None
    inputs: tuple[str, ...]
    actions: tuple[str, ...]
    variables: dict[str, tuple[Callable, str]]
    metrics: dict[str, Callable]
    outcome: Callable | None
    success_return: float | None
    seeds: dict[str, range]
    default_model: str                 # file name of the default policy: under armedit/tasks/<robot>/models/ for a
                                       # built-in task, under <workspace>/models/ for a workspace task file
    hardware: dict | None = None
    policy_loader: Callable | None = None   # classic adapter files: how to load their policy

    @property
    def key(self) -> str:
        return f"{self.robot}/{self.name}"

    def load_default_policy(self, models_dir: Path | None = None):
        """The default policy: from the policy_loader if set, else `default_model` in `models_dir` (a workspace
        task: <workspace>/models/, where `armedit train` writes) or, without one, in the package."""
        if self.policy_loader is not None:
            return self.policy_loader()
        from armedit.policy import load_torch
        if models_dir is not None:
            path = Path(models_dir) / self.default_model
            if not path.is_file():
                raise FileNotFoundError(f"no policy for {self.key} at {path}; train one first: "
                                        f"armedit train {self.key}")
            return load_torch(path)
        res = files(f"armedit.tasks.{self.robot}").joinpath("models", self.default_model)
        with as_file(res) as path:
            return load_torch(path)

    def as_adapter_namespace(self) -> dict:
        """The module-level names a classic task adapter file defines (NAME is the registry key; the
        legacy adapter shims, see SDP/legacy, override it with their old run-directory name)."""
        model = files(f"armedit.tasks.{self.robot}").joinpath("models", self.default_model)
        with as_file(model) as path:
            model_path = path
        ns = dict(NAME=self.key, DESCRIPTION=self.description, make_env=self.make_env,
                  load_policy=self.load_default_policy, ACTIONS=list(self.actions), INPUTS=list(self.inputs),
                  VARIABLES=dict(self.variables), METRICS=dict(self.metrics), SUCCESS_RETURN=self.success_return,
                  SEEDS=dict(self.seeds), MODEL=model_path)
        if self.outcome is not None:
            ns["outcome"] = self.outcome
        return ns
