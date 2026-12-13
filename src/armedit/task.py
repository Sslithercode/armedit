"""Task adapters. A task adapter is one Python file that tells the tools everything task-specific.
See references/task-adapter.md and templates/task_template.py.

Required in the adapter:
    NAME            short id, used for the run directory
    DESCRIPTION     the plain-text description of what the policy does
    make_env()      returns a fresh gymnasium-compatible env
    load_policy()   returns an armedit.policy.MLPPolicy
    ACTIONS         names: one per discrete action, or one per continuous action dimension
    VARIABLES       {name: (fn(obs_batch) -> array, "continuous" | "binary")}: the vocabulary of rules
Optional:
    outcome(last_reward, terminated, truncated, info) -> str   e.g. "success" / "wrong_bin" / "dropped" / "timeout"
    SUCCESS_RETURN  return counted as "solved"
    METRICS         {name: fn(actions) -> float}  per-episode action metrics, for edit targets
                    actions: int array (discrete) or (T, dims) float array (continuous)
    SEEDS           override any of the default seed ranges below
    INPUTS          names of the raw observation dims, in order (lets edits and probes name inputs)
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

DEFAULT_SEEDS = {
    "train": range(0, 40),        # state bank: fitting conditions, formulas, clusters
    "val": range(40, 50),         # state bank: checking rules
    "test": range(50, 60),        # state bank: held out, final evaluation only
    "val_extra": range(60, 80),   # state bank top-up for val (armedit setup --extra-val-episodes N); optional
    "screen": range(0, 10),       # rollouts: ranking units
    "select": range(0, 20),       # rollouts: choosing an edit
    "val_rollouts": range(100, 130),   # rollouts: verifying rules and edits
    "test_rollouts": range(1000, 1030),  # rollouts: held out, final evaluation only
}


class Task:
    """What the tools run against. `source` is a TaskSpec, a registry name ("so100/sort") or the path of a
    task adapter file. `ref` is the string a worker process rebuilds the task from (registry name or
    absolute adapter path); `workspace` (a Path or None) is where non-built-in names are looked up. `base` (a Path
    or None): the weights file load_policy() loads instead of the task's default policy: the run's active version
    (armedit.ops.context sets it; rollout workers receive it as an init argument)."""

    def __init__(self, source, workspace=None, base=None):
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.base = Path(base) if base is not None else None
        self.path, self.mod, self.spec, self.source_file = None, None, None, None
        if _is_adapter_path(source):
            self._load_adapter(Path(source).resolve())
            self.ref = str(self.path)
        else:
            if isinstance(source, str):
                from .registry import get_task_with_source
                source, self.source_file = get_task_with_source(source, self.workspace)
            self._load_spec(source)
            self.ref = source.key

    def _load_adapter(self, path):
        self.path = path
        spec = importlib.util.spec_from_file_location(f"task_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.mod = mod
        for req in ("NAME", "DESCRIPTION", "make_env", "load_policy", "ACTIONS", "VARIABLES"):
            if not hasattr(mod, req):
                raise ValueError(f"task adapter {path} is missing {req}")
        self.name, self.description = mod.NAME, mod.DESCRIPTION
        self.actions, self.variables = list(mod.ACTIONS), dict(mod.VARIABLES)
        self.metrics = dict(getattr(mod, "METRICS", {}))
        self.success_return = getattr(mod, "SUCCESS_RETURN", None)
        self.inputs = list(getattr(mod, "INPUTS", []))
        self.seeds = _seeds(getattr(mod, "SEEDS", {}))

    def _load_spec(self, spec):
        self.spec = spec
        self.name, self.description = spec.key, spec.description      # run dir: runs/<robot>/<task>
        self.actions, self.variables = list(spec.actions), dict(spec.variables)
        self.metrics = dict(spec.metrics)
        self.success_return = spec.success_return
        self.inputs = list(spec.inputs)
        self.seeds = _seeds(spec.seeds)

    def make_env(self):
        return self.spec.make_env() if self.spec else self.mod.make_env()

    def load_policy(self):
        # the run's active version (base + accepted edit layers, armedit.versions): set explicitly, never read from
        # the environment
        if self.base is not None:
            from .policy import load_torch
            return load_torch(self.base)
        if self.spec is None:
            return self.mod.load_policy()
        # a workspace task file's policy lives in <workspace>/models/ (armedit train's default output)
        models = self.workspace / "models" if (self.source_file is not None and self.workspace is not None) else None
        return self.spec.load_default_policy(models)

    def policy_file(self):
        """The file the task's default policy is loaded from (None when a loader function hides it): a classic
        adapter's MODEL, <workspace>/models/<default_model> for a workspace task file, else the package's model."""
        if self.spec is None:
            m = getattr(self.mod, "MODEL", None)
            return Path(m) if m else None
        if getattr(self.spec, "policy_loader", None) is not None:
            return None
        if self.source_file is not None and self.workspace is not None:
            return self.workspace / "models" / self.spec.default_model
        try:
            from importlib.resources import files
            p = Path(str(files(f"armedit.tasks.{self.spec.robot}").joinpath("models", self.spec.default_model)))
        except (ModuleNotFoundError, TypeError, ValueError):
            return None
        return p if p.is_file() else None

    def outcome(self, last_reward, terminated, truncated, info):
        fn = self.spec.outcome if self.spec else getattr(self.mod, "outcome", None)
        if fn is not None:
            return fn(last_reward, terminated, truncated, info)
        return "timeout" if truncated else "terminated"


def _is_adapter_path(source):
    if isinstance(source, Path):
        return True
    return isinstance(source, str) and (source.endswith(".py") or Path(source).is_file())


def _seeds(over):
    return {**DEFAULT_SEEDS, **{k: range(*v) if isinstance(v, tuple) else v for k, v in dict(over).items()}}


def run_dir(task, override=None):
    d = Path(override) if override else Path.cwd() / "runs" / task.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def policy_hash(policy):
    h = hashlib.sha1()
    for t in policy.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def episode_metrics(task, actions, states=None):
    """METRICS functions take (actions) or (actions, states)."""
    import inspect
    out = {}
    for k, fn in task.metrics.items():
        two = len(inspect.signature(fn).parameters) >= 2
        out[k] = float(fn(actions, states) if two else fn(actions))
    return out


def action_summary(task, actions, discrete):
    if discrete:
        a = np.asarray(actions, dtype=int)
        return {f"share_{n}": float(np.mean(a == i)) for i, n in enumerate(task.actions)}
    a = np.asarray(actions, dtype=float)
    return {**{f"mean_{n}": float(a[:, i].mean()) for i, n in enumerate(task.actions)},
            **{f"absmean_{n}": float(np.abs(a[:, i]).mean()) for i, n in enumerate(task.actions)}}
