"""Rollouts: run episodes with an intervention spec and/or an edit, in parallel, cached on disk.

Every episode result is cached in <run>/cache.sqlite by (policy weights hash, intervention spec,
edit ops, seed), so repeating an experiment, or reusing the baseline, costs nothing.
"""

import atexit
import copy
import json
import multiprocessing as mp
import os
import sqlite3

import numpy as np

from . import edit as edit_mod
from .conditions import eval_condition, variable_values
from .interventions import compile_spec, key
from .policy import intervene
from .behavior import compute_behaviors
from .task import Task, action_summary, episode_metrics, policy_hash

# ---------------------------------------------------------------- one episode


def run_episode(task, policy, seed, spec=None, record=False, behaviors=None):
    env = task.make_env()
    fns = compile_spec(spec, task.variables)
    conds = [op for op in (spec or []) if "when" in op or "unless" in op]
    obs, _ = env.reset(seed=int(seed))
    total, done, steps, n_int = 0.0, False, 0, 0
    states, actions = [], []
    r, term, trunc, info = 0.0, False, False, {}
    with intervene(policy, fns):
        while not done:
            if conds:
                vals = variable_values(obs[None], task.variables)
                active = any(("when" not in op or eval_condition(op["when"], vals)[0]) and
                             ("unless" not in op or not eval_condition(op["unless"], vals)[0]) for op in conds)
                n_int += int(active)
            elif spec:
                n_int += 1
            a = policy.act(obs)
            states.append(np.asarray(obs, dtype=np.float32))     # cheap; metrics and behaviors may need them
            actions.append(a)
            obs, r, term, trunc, info = env.step(a)
            total += float(r)
            steps += 1
            done = term or trunc
    env.close()
    out = {"seed": int(seed), "return": total, "length": steps,
           "outcome": task.outcome(float(r), bool(term), bool(trunc), info),
           "intervened_frac": n_int / max(steps, 1),
           **action_summary(task, actions, policy.discrete), **episode_metrics(task, np.asarray(actions), np.asarray(states))}
    if behaviors:
        # obs is now the final observation (after the last step), for "final:" metrics
        out.update(compute_behaviors(task, states, actions, policy.discrete, behaviors, total, steps, out["outcome"],
                                     final_state=np.asarray(obs, dtype=np.float32)))
    if record:
        out["_states"] = np.array(states)
    return out


# ---------------------------------------------------------------- workers

_W = {}


def _init(task_ref, workspace=None, base=None):
    """A worker: `base` is the weights file of the run's active version (Task.base; built and verified by the parent
    before any worker starts), so a worker loads it by path."""
    import torch
    torch.set_num_threads(1)
    _W["task"] = Task(task_ref, workspace, base)
    _W["base"] = _W["task"].load_policy()
    _W["edits"] = {}


def _policy_for(edit_ops):
    if not edit_ops:
        return _W["base"]
    k = json.dumps(edit_ops, sort_keys=True)
    if k not in _W["edits"]:
        _W["edits"][k] = edit_mod.apply(_W["base"], edit_ops)[0]
    return _W["edits"][k]


def _job(args):
    seed, spec, edit_ops, record, behaviors = args
    return run_episode(_W["task"], _policy_for(edit_ops), seed, spec, record, behaviors)


# ---------------------------------------------------------------- runner

_EPISODE_CODE = ("rollouts.py", "behavior.py", "task.py", "interventions.py", "policy.py", "edit.py", "conditions.py")


def _armedit_task_files(task):
    """Source files inside armedit that decide a task's episodes: the modules defining its callables (env,
    expert, outcome, variables, metrics, policy loader), the environment base (armedit.envs), the robot's
    shared task parts and its robot package."""
    import inspect
    from pathlib import Path
    pkg = Path(__file__).resolve().parent
    fns = [task.make_env, task.outcome, *(f for f, _ in task.variables.values()), *task.metrics.values()]
    if task.spec is not None:
        fns += [task.spec.make_env, task.spec.make_expert, task.spec.outcome, task.spec.policy_loader]
    elif task.mod is not None:
        fns += [getattr(task.mod, "make_env", None), getattr(task.mod, "load_policy", None), getattr(task.mod, "outcome", None)]
    files = set((pkg / "envs").glob("*.py"))
    for fn in fns:
        mod = inspect.getmodule(fn) if fn is not None else None
        f = getattr(mod, "__file__", None)
        if not f or not mod.__name__.startswith("armedit."):
            continue
        files.add(Path(f).resolve())
        parts = mod.__name__.split(".")
        if len(parts) >= 3 and parts[1] == "tasks":        # armedit.tasks.<robot>.*: shared parts + base spec code
            files |= set((pkg / "tasks" / parts[2]).glob("*.py"))
            files.add(pkg / "tasks" / "base.py")
    if task.spec is not None:
        files |= set((pkg / "robots" / task.spec.robot).glob("*.py"))
    return files


def code_hash(task):
    """Hash of the code and library versions that decide an episode's result: the task (its adapter file, or
    the source of the modules its TaskSpec is built from), every project module an adapter imports, armedit's
    environment code, the skill modules that run episodes and compute metrics, and the armedit, mujoco, torch
    and numpy versions. Part of the cache key, so editing a metric or the environment, or upgrading the
    simulator, never serves stale results."""
    import hashlib
    import sys
    from pathlib import Path
    import mujoco
    import torch
    import armedit
    h = hashlib.sha1()
    for k, v in (("armedit", armedit.__version__), ("mujoco", mujoco.__version__), ("torch", torch.__version__),
                 ("numpy", np.__version__)):
        h.update(f"{k}=={v};".encode())
    here = Path(__file__).resolve().parent
    files = {here / f for f in _EPISODE_CODE} | _armedit_task_files(task)
    if task.path is not None:
        h.update(task.path.read_bytes())
        project = task.path.parents[1]
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if not f:
                continue
            p = Path(f).resolve()
            # project modules only: not the environment, not the package itself (hashed via _EPISODE_CODE), and not
            # tool/agent configuration under the project's .claude/ (Claude Code skills and hooks)
            if project in p.parents and not ({".venv", "site-packages", "armedit", ".claude"} & set(p.parts)) and p != task.path:
                files.add(p)
    else:
        h.update(task.name.encode())
        src = getattr(task, "source_file", None)
        if src is not None:           # a workspace task file: editing it changes the cache key
            h.update(Path(src).read_bytes())
    for p in sorted(files):
        if p.exists():
            h.update(str(p.name).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


class Runner:
    def __init__(self, task, run_dir, workers=None, behaviors=None):
        self.task, self.run_dir = task, run_dir
        self.behaviors = behaviors or None   # group behaviors measured in every episode (behavior.py)
        self.base = task.load_policy()
        self.base_hash = policy_hash(self.base)
        self.code_hash = code_hash(task)
        self.workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
        self._pool = None
        self.db = sqlite3.connect(str(run_dir / "cache.sqlite"))
        self.db.execute("CREATE TABLE IF NOT EXISTS ep (k TEXT PRIMARY KEY, v TEXT)")

    def _pool_get(self):
        # A ProcessPoolExecutor, not multiprocessing.Pool: when a worker dies (killed, out of memory, a crash in the
        # simulator or in the adapter's import), Pool.map waits forever for the lost task while it keeps respawning
        # workers; the executor raises BrokenProcessPool instead, so a command fails with an error, never hangs.
        if self._pool is None:
            from concurrent.futures import ProcessPoolExecutor
            self._pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                             initargs=(self.task.ref, self.task.workspace, getattr(self.task, "base", None)))
            atexit.register(self.close)
        return self._pool

    def _map(self, jobs):
        """Run episode jobs on the worker pool, results in order; chunks so every worker gets several."""
        chunk = max(1, len(jobs) // (self.workers * 4))
        return list(self._pool_get().map(_job, jobs, chunksize=chunk))

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _key(self, seed, spec, edit_ops):
        b = f"|{key(self.behaviors)}" if self.behaviors else ""
        return f"{self.base_hash}|{self.code_hash}|{key(edit_ops)}|{key(spec)}|{int(seed)}{b}"

    def episodes(self, seeds, spec=None, edit_ops=None, record=False):
        seeds = [int(s) for s in seeds]
        results, todo = {}, []
        if not record:
            for s in seeds:
                row = self.db.execute("SELECT v FROM ep WHERE k=?", (self._key(s, spec, edit_ops),)).fetchone()
                if row:
                    results[s] = json.loads(row[0])
                else:
                    todo.append(s)
        else:
            todo = seeds
        if todo:
            jobs = [(s, spec, edit_ops, record, self.behaviors) for s in todo]
            out = self._map(jobs) if len(jobs) > 1 and self.workers > 1 else [
                run_episode(self.task, edit_mod.apply(self.base, edit_ops)[0] if edit_ops else self.base, *j[:2], record,
                            self.behaviors)
                for j in jobs]
            for s, r in zip(todo, out):
                results[s] = r
                if not record:
                    self.db.execute("INSERT OR REPLACE INTO ep VALUES (?, ?)", (self._key(s, spec, edit_ops), json.dumps(r)))
            self.db.commit()
        return [results[s] for s in seeds]

    def stats(self, seeds, spec=None, edit_ops=None):
        return summarize(self.task, self.episodes(seeds, spec, edit_ops))

    def many_edits(self, seeds, edits, spec=None):
        """Run several edit-op lists at once (one pool map), returning a list of stats in order."""
        seeds = [int(s) for s in seeds]
        pending = [(i, s) for i, e in enumerate(edits) for s in seeds
                   if not self.db.execute("SELECT 1 FROM ep WHERE k=?", (self._key(s, spec, e),)).fetchone()]
        if pending:
            jobs = [(s, spec, edits[i], False, self.behaviors) for i, s in pending]
            out = self._map(jobs)
            for (i, s), r in zip(pending, out):
                self.db.execute("INSERT OR REPLACE INTO ep VALUES (?, ?)", (self._key(s, spec, edits[i]), json.dumps(r)))
            self.db.commit()
        return [self.stats(seeds, spec, e) for e in edits]

    def many(self, seeds, specs, edit_ops=None):
        """Run several specs at once (one pool map), returning a list of stats in order."""
        seeds = [int(s) for s in seeds]
        pending = [(i, s) for i, sp in enumerate(specs) for s in seeds
                   if not self.db.execute("SELECT 1 FROM ep WHERE k=?", (self._key(s, sp, edit_ops),)).fetchone()]
        if pending:
            jobs = [(s, specs[i], edit_ops, False, self.behaviors) for i, s in pending]
            out = self._map(jobs)
            for (i, s), r in zip(pending, out):
                self.db.execute("INSERT OR REPLACE INTO ep VALUES (?, ?)", (self._key(s, specs[i], edit_ops), json.dumps(r)))
            self.db.commit()
        return [self.stats(seeds, sp, edit_ops) for sp in specs]


def summarize(task, eps):
    rets = np.array([e["return"] for e in eps])
    out = {"n": len(eps), "returns": rets.tolist(), "mean_return": float(rets.mean()),
           "std_return": float(rets.std()), "mean_length": float(np.mean([e["length"] for e in eps])),
           "intervened_frac": float(np.mean([e["intervened_frac"] for e in eps]))}
    if task.success_return is not None:
        out["solved"] = float(np.mean(rets >= task.success_return))
    outcomes = [e["outcome"] for e in eps]
    for o in sorted(set(outcomes)):
        out[f"outcome_{o}"] = outcomes.count(o) / len(outcomes)
    skip = {"seed", "return", "length", "outcome", "intervened_frac"}
    for k in eps[0]:
        if k not in skip and not k.startswith("_"):
            v = np.array([e.get(k, np.nan) for e in eps], dtype=float)
            out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out


def short(stats):
    s = f"return {stats['mean_return']:7.1f}"
    if "solved" in stats:
        s += f"  solved {stats['solved']:4.0%}"
    for k, v in stats.items():
        if k.startswith("outcome_"):
            s += f"  {k[8:]} {v:4.0%}"
    return s


def paired_p(base_returns, new_returns):
    from scipy.stats import ttest_rel
    b, n = np.asarray(base_returns), np.asarray(new_returns)
    if np.allclose(b, n):
        return 1.0
    return float(ttest_rel(b, n, alternative="greater").pvalue)
