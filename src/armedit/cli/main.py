"""`armedit` command line: `armedit init [DIR]`, `armedit tasks`, and `armedit <command> --task so100/sort
[--workspace W] ...` for every operation in armedit.ops.COMMANDS. `legacy_main()` is the compatibility
interface of the original research CLI (`<command> --task <adapter.py or name> [--run <dir>]`), for callers and
scripts that still pass a classic adapter file and an explicit run folder."""
from __future__ import annotations

import argparse
import json
import sys

from ..ops import COMMANDS
from ..ops.commands import option, run_op
from ..ops.context import context, legacy_key
from ..registry import UnknownTaskError
from ..workspace import NoWorkspaceError, find_workspace, init_workspace

LEGACY_DOC = """armedit compatibility interface. Run `<prog> <command> --help` for each command's options.

    setup        inspect the model, check it does what the description says, build the state bank,
                 measure null baselines
    survey       switch off every live unit of a layer in rollouts; rank by damage
    profile      everything about one unit: when it fires, what it pushes, suggested rule
    check-rule   verify a rule (neuron, multi-job or tonic); --save writes it to the rulebook
    split-jobs   a unit that fires in several situations: jobs, fires_when, matters_when
    groups       find correlated units that may cover for each other; check-group verifies one
    trace        which earlier-layer units drive a unit; AND / OR pairs
    probe        is a variable stored in a layer, and is it used?
    regimes      operating modes with one linear controller each, flown instead of the network
    run          any intervention spec, in rollouts and on states (open-ended experiments)
    gap          record a unit you could not explain, with the reason
    rulebook     show rules, gaps and coverage
    final-eval   frozen rules on the held-out test data (the only command that reads it)
    edit-screen  candidate edits for a request (which rule units, which scale)
    edit-check   confirm an edit: target met, safe, beats random edits, side effects; --save
    edit-undo    restore the original weights from a saved edit and verify they match exactly

Behavior-group workflow (SKILL.md; each command writes its checkpoint to groups/<g>/status.yaml):
    group-check      step 1   validate group.yaml (--confirmed-by user|assumed)
    localize         step 2   candidates for all members at once: single units and coupled sets vs nulls
    subsets          step 2b  split members by shared candidates; card skeletons
    check-rule --group G --member M   step 3 mechanism, on the member's metric (set-type for sets)
    set-type         step 3   OR / AND / additive for a coupled set
    design-unit      step 3 for a NEW unit (add_unit edit): does its detector fire exactly where intended? (no rollouts)
    coupling         step 4   inside / outside the group, compensation
    sensitivity      step 5   dose curve, safe range, efficiency
    group-rulebook   checkpoint A; then final-eval --group G (once per group version)
    request-check    step 6;  plan-check  step 7 (--approved-by);  edit-check --group G --name N  step 8
    edit-accept      append a checked edit to the run's stack as a layer; it becomes the active version
    status           where the group is, what failed, what to do next, stale cards
    verdict          close a unit candidate as a failure mode (--kind failure_mode): off only by breaking the task
Group steps refuse to run before their prerequisite checkpoint passes, unless --force-reason '<why>'
(logged to decisions.md).

Versions (accepted edits are layers over a frozen base; versions/stack.yaml in the run folder):
    history          the stack: each layer's request, verdict, enabled, verified_on; the active version
    show --edit E    one layer: ops, verdict, touched weights, whether its direction files changed
    diff --from V [--to V]   layers added/removed and the weight tensors that differ
    enable / disable / revert --edit E   turn layers on/off (revert: it and every later one)
    checkout --version V     make an earlier version (a prefix of the stack) active
    verify --edit E  re-run a layer's edit-check on the layers below it now
    merge --out F [--force-reason R]   the active version as one weights file + F.manifest.json

Every command takes --task <adapter.py> and optionally --run <dir> (default: the workspace's run folder for the
task, or runs/<task NAME> under the current folder when there is no workspace).
"""


def _add_params(p, cmd):
    for prm in cmd.params:
        kw = {"help": prm.help or None}
        if prm.flag:
            p.add_argument(option(prm), action="store_true", **kw)
            continue
        if prm.type is not str:
            kw["type"] = prm.type
        if prm.required:
            kw["required"] = True
        if prm.default is not None:
            kw["default"] = prm.default
        if prm.choices:
            kw["choices"] = list(prm.choices)
        p.add_argument(option(prm), **kw)


def _params(cmd, args):
    return {prm.name: getattr(args, prm.name) for prm in cmd.params}


def _print(result):
    print(json.dumps(result, indent=1, default=float))


# ---------------------------------------------------------------- armedit

def build_parser():
    ap = argparse.ArgumentParser(prog="armedit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="create a workspace (armedit.toml, folders, example runs)")
    p.add_argument("dir", nargs="?", default=".")
    p.add_argument("--robot", default="so100")
    p.add_argument("--no-examples", action="store_true", help="do not copy the example runs")
    p = sub.add_parser("tasks", help="list the registered tasks")
    p.add_argument("--workspace", help="also list this workspace's tasks (default: the current workspace, if any)")
    p = sub.add_parser("train", help="train a policy by copying a task's scripted expert (armedit train so100/sort)",
                       add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER, help="see `armedit train --help`")
    p = sub.add_parser("hardware", help="the real arm: calibrate, check, run a network (armedit hardware --help)",
                       add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("new-task", help="write a working task skeleton to <workspace>/tasks/<name>.py")
    p.add_argument("name")
    p.add_argument("--robot", default="so100")
    p.add_argument("--workspace", help="workspace folder (default: $ARMEDIT_WORKSPACE or the nearest armedit.toml)")
    for cmd in COMMANDS.values():
        p = sub.add_parser(cmd.name, help=cmd.help)
        p.add_argument("--task", required=True, help="task: registry name (e.g. so100/sort) or adapter .py")
        p.add_argument("--workspace", help="workspace folder (default: $ARMEDIT_WORKSPACE or the nearest armedit.toml)")
        _add_params(p, cmd)
    return ap


def _workspace_or_none(explicit=None):
    try:
        return find_workspace(explicit)
    except NoWorkspaceError:
        if explicit is not None:
            raise
        return None


def main(argv=None) -> int:
    rest = list(argv) if argv is not None else sys.argv[1:]
    if rest[:1] == ["train"]:       # argparse's REMAINDER drops leading options such as `train --help`
        from ..train.bc import main as train_main
        return train_main(rest[1:])
    if rest[:1] == ["hardware"]:
        from ..hardware.cli import main as hardware_main
        return hardware_main(rest[1:])
    args = build_parser().parse_args(argv)
    if args.cmd == "init":
        ws = init_workspace(args.dir, robot=args.robot, examples=not args.no_examples)
        print(f"workspace ready: {ws.root}")
        return 0
    if args.cmd == "tasks":
        from ..registry import tasks
        try:
            ws = _workspace_or_none(args.workspace)
        except NoWorkspaceError as e:
            sys.exit(str(e))
        for key, spec in sorted(tasks(ws.root if ws else None).items()):
            print(f"{key}\t{spec.description.split('. ')[0]}")
        return 0
    if args.cmd == "train":
        from ..train.bc import main as train_main
        return train_main(args.rest)
    try:
        ws = find_workspace(args.workspace)
    except NoWorkspaceError as e:
        sys.exit(str(e))
    if args.cmd == "new-task":
        from ..tasks.template import write_task
        try:
            path = write_task(ws.root, args.name, args.robot)
        except ValueError as e:
            sys.exit(str(e))
        print(f"wrote {path}; it is now task {args.robot}/{args.name}")
        return 0
    cmd = COMMANDS[args.cmd]
    try:
        result = run_op(cmd.name, args.task, ws, argv=list(argv) if argv is not None else sys.argv[1:],
                        **_params(cmd, args))
    except UnknownTaskError as e:
        sys.exit(str(e.args[0]))
    _print(result)
    return 0


# ---------------------------------------------------------------- compatibility: the original research CLI

def build_legacy_parser():
    ap = argparse.ArgumentParser(description=LEGACY_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in COMMANDS.values():
        p = sub.add_parser(cmd.name, help=cmd.help)
        p.add_argument("--task", required=True, help="task adapter .py")
        p.add_argument("--run", help="run directory (default runs/<task NAME>)")
        _add_params(p, cmd)
    return ap


def legacy_context(task, run=None, workspace=None):
    """The context legacy_main builds: an explicit --run is used as given (relative to the current folder);
    without one, the workspace's run folder for the task (adapter shims map to their registry key), or with no
    workspace today's runs/<task NAME>."""
    ctx = context(task, workspace, run)
    ctx["key"] = legacy_key(ctx["task"])
    return ctx


def legacy_main(argv=None):
    """The original research CLI's interface: `<command> --task <adapter.py | name> [--run <dir>] ...`; prints the
    result."""
    args = build_legacy_parser().parse_args(argv)
    ws = _workspace_or_none()
    cmd = COMMANDS[args.cmd]
    try:
        result = run_op(cmd.name, args.task, ws, run=args.run, argv=list(argv) if argv is not None else sys.argv[1:],
                        **_params(cmd, args))
    except UnknownTaskError as e:
        sys.exit(str(e.args[0]))
    _print(result)


if __name__ == "__main__":
    sys.exit(main())
