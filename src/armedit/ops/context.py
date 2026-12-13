"""Plumbing shared by every operation: the context (task, run folder, thresholds), the rollout runner, and
`emit`, which saves results/<command>.json and appends a log.jsonl line."""
from __future__ import annotations

import copy
import json
import time

from .. import __version__, checks, rollouts, versions
from ..task import Task, run_dir


class OpRefused(SystemExit):
    """A command refused to run (a checkpoint gate, an op kind it does not handle): a SystemExit, so the
    CLI exits 1 with the message (the original research CLI's message). `result` is the refusal parsed as JSON
    (None if it is text)."""

    def __init__(self, code):
        super().__init__(code)
        try:
            self.result = json.loads(code) if isinstance(code, str) else None
        except ValueError:
            self.result = None


def parse_unit(u):
    layer, j = u.split(".n")
    return layer, int(j)


def emit(ctx, command, result, target=""):
    """Save the full result, log the call, and return the result (the CLI prints it). The saved results file and the
    log line also record the version the command ran on (ctx["version"]); the returned result is left as it is (the
    golden comparisons read it)."""
    rd = ctx["run"]
    (rd / "results").mkdir(exist_ok=True)
    name = f"{command}{'-' + target if target else ''}".replace("/", "_").replace(" ", "")
    # a result with its own `version` (merge, checkout, enable, ...) keeps it
    saved = {"version": ctx.get("version"), **result, "armedit_version": __version__} if isinstance(result, dict) \
        else result
    (rd / "results" / f"{name}.json").write_text(json.dumps(saved, indent=1, default=float))
    with open(rd / "log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "command": command, "args": ctx["argv"],
                            "seconds": round(time.time() - ctx["t0"], 1),
                            "passed": result.get("passed") if isinstance(result, dict) else None,
                            "armedit_version": __version__, "version": ctx.get("version")}, default=float) + "\n")
    return result


def legacy_key(task):
    """The registry key a task's runs live under in a workspace: the registry key itself, or for a classic
    adapter file its NAME, mapped to a registered key when it is one with its first '/' written '_'
    (NAME "so100_sort" -> "so100/sort")."""
    if task.spec is not None:
        return task.ref
    from ..registry import tasks
    guess = task.name.replace("_", "/", 1)
    return guess if guess in tasks(task.workspace) else task.name


def context(task, workspace, run=None, argv=None):
    """task: a Task, a registry name or an adapter path. run: an explicit run folder (relative to the current
    folder, as the compatibility --run); otherwise the workspace's run folder for the task (with no workspace,
    runs/<task NAME> under the current folder).

    The run's active version (armedit.versions) is built here, in this process, before any rollout worker starts:
    its effective policy is cached at versions/cache/<version>.pt, `task.base` is set to that file (workers get the
    same path as an init argument) and ctx["version"] to its id. The first command on a run creates its stack (an
    old run's base/current.pt is imported once as a merged base). A Task passed in is copied, not changed."""
    ws_root = workspace.root if workspace is not None else None
    t = copy.copy(task) if isinstance(task, Task) else Task(task, workspace=ws_root)
    if run:
        rd = run_dir(t, run)
    elif workspace is not None:
        rd = workspace.run_dir(legacy_key(t))
    else:
        rd = run_dir(t)
    t.base, version = None, None
    try:
        stack, base = versions.run_base(rd, t.load_policy, t.policy_file())
    except ValueError as e:              # a hand-edited stack.yaml (an active version that names no prefix, ...)
        raise SystemExit(f"this run's stack ({versions.versions_dir(rd) / 'stack.yaml'}) can't be read: {e}") from None
    except FileNotFoundError:
        if (versions.versions_dir(rd) / "stack.yaml").exists():
            raise
        stack = None                 # no policy yet (a workspace task not trained yet): nothing to version
    if stack is not None:
        b = versions.base_id(base)
        if b != stack.base:
            raise SystemExit(f"this run's stack was built on base {stack.base}; the task's policy is now {b} "
                             f"(retrained?). Move {versions.versions_dir(rd)}/ aside or use a new run.")
        try:
            _, version, path = versions.effective_policy(rd, base, stack)
        except ValueError as e:
            raise SystemExit(f"this run's active version can't be built: {e}") from None
        t.base = path.resolve()
    # root: where relative file paths stored in run files are read from (None: the current folder, the
    # compatibility path)
    root = workspace.root if (workspace is not None and not run) else None
    return {"task": t, "run": rd, "root": root, "argv": list(argv or []), "t0": time.time(),
            "T": checks.thresholds(rd), "version": version}


def runner(ctx, group=None):
    """With a group, every episode also measures the group's members and neighbors."""
    if "runner" not in ctx:
        behaviors = None
        if group:
            from .. import behavior as B
            g = B.load_group(B.group_dir(ctx["run"], group))
            B.ABSOLUTE = {b["name"] for b in g.get("members", []) + g.get("neighbors", []) if b.get("change") == "absolute"}
            behaviors = B.behavior_specs(g)
        ctx["runner"] = rollouts.Runner(ctx["task"], ctx["run"], behaviors=behaviors)
    return ctx["runner"]


def seeds(ctx, name):
    return list(ctx["task"].seeds[name])


def trim(stats):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items() if k != "returns"}


def survey_path(ctx):
    return ctx["run"] / "survey.json"


def wf(fn, label):
    """A behavior-group workflow step (armedit.workflow) as a command: run it, emit under group-member-cand-name."""
    def cmd(ctx, args):
        target = "-".join(str(x) for x in (getattr(args, "group", None), getattr(args, "member", None),
                                           getattr(args, "cand", None), getattr(args, "name", None)) if x)
        return emit(ctx, label, fn(ctx, args), target)
    cmd.__name__ = f"wf_{fn.__name__}"
    return cmd

