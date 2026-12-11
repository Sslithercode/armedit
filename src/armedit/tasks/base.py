"""TaskSpec: everything task-specific the tools need, in one frozen record (the packaged successor of
the old task-adapter files; see armedit.task for the adapter protocol it mirrors)."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import as_file, files
from typing import Callable

import gymnasium as gym

from armedit.envs.base import Expert


@dataclass(frozen=True)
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
    default_model: str                 # resource name under armedit/tasks/<robot>/models/
    hardware: dict | None = None

    @property
    def key(self) -> str:
        return f"{self.robot}/{self.name}"

    def load_default_policy(self):
        from armedit.policy import load_torch
        res = files(f"armedit.tasks.{self.robot}").joinpath("models", self.default_model)
        with as_file(res) as path:
            return load_torch(path)
