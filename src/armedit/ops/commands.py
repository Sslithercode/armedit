"""The command table: every command of the original research CLI with the same names, parameters, defaults,
choices and help, and `run_op`, which runs one of them and returns its result."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

from . import edits, groups, inspect
from . import versions as ver
from .context import OpRefused, context


@dataclass(frozen=True)
class Param:
    name: str                 # python name; the CLI option is --<name with - for _>
    type: type = str
    required: bool = False
    default: Any = None
    choices: tuple | None = None
    help: str = ""
    flag: bool = False        # store_true option (type bool, default False)


@dataclass(frozen=True)
class Command:
    name: str
    fn: Callable[[dict, SimpleNamespace], dict]
    help: str
    params: tuple[Param, ...]
    group: bool = False       # a behavior-group workflow step: --group required, --force-reason


def P(name, type=str, **kw):
    return Param(name, type, **kw)


def F(name, help=""):
    return Param(name, bool, default=False, help=help, flag=True)


FORCE_HELP = "run although the prerequisite checkpoint hasn't passed (logged)"
GROUP = (P("group", required=True, help="behavior group name (runs/<task>/groups/<name>/)"),
         P("force_reason", help=FORCE_HELP))


def _cmd(name, fn, help_, *params):
    return Command(name, fn, help_, tuple(params))


def _grp(name, help_, *params):
    return Command(name, groups.COMMANDS[name], help_, GROUP + tuple(params), group=True)


_TABLE = [
    _cmd("setup", inspect.cmd_setup, "inspect, baseline, state bank, null baselines",
         F("no_bank"),
         P("null_units", int, default=10),
         P("extra_val_episodes", int, default=0,
           help="record N more episodes' states (seeds SEEDS['val_extra']) into the val bank's extra file, "
                "for rare units' MCC checks; on an existing bank only this runs")),
    _cmd("survey", inspect.cmd_survey, "switch off every live unit of a layer in rollouts",
         P("layer", help="L1, L2, ... or all (default: last hidden layer)"),
         P("top", int, default=15),
         P("max_units", int, default=400, help="roll out at most this many units (by state score)")),
    _cmd("profile", inspect.cmd_profile, "profile one unit",
         P("unit", required=True)),
    _cmd("check-rule", inspect.cmd_check_rule, "verify a unit rule; --save to write it",
         P("unit", required=True),
         P("fires_when"),
         P("matters_when"),
         F("tonic"),
         P("strength"),
         P("meaning", help="your plain-language reading of the rule"),
         P("effect_min", float, default=0.3, help="list outputs pushed at least this share of the biggest push"),
         F("save"),
         P("group", help="behavior group: measure the rule on --member's metric and save it to the card"),
         P("member", help="member behavior (with --group)"),
         P("threshold", float, help="firing threshold (default: half the unit's mean positive activation)"),
         F("replace", help="with --group --save: overwrite the card's rule even if the earlier one scored better"),
         P("force_reason", help=FORCE_HELP)),
    _cmd("split-jobs", inspect.cmd_split_jobs, "jobs for a unit that fires in several situations",
         P("unit", required=True)),
    _cmd("groups", inspect.cmd_groups, "find candidate redundant groups in a layer",
         P("layer"),
         P("min_corr", float, default=0.8)),
    _cmd("check-group", inspect.cmd_check_group, "verify a group on val rollouts",
         P("layer", required=True),
         P("units", required=True, help="comma-separated unit indices"),
         P("meaning"),
         F("save")),
    _cmd("trace", inspect.cmd_trace, "drivers of a unit; AND / OR pairs",
         P("unit", required=True)),
    _cmd("probe", inspect.cmd_probe, "is a variable stored in a layer (or the inputs), and used? saves its shift direction",
         P("variable", required=True),
         P("layer", help="input, L1, L2, ... (default: last hidden layer)"),
         P("scope", help="fit and test only on states where this condition holds"),
         P("keep_fixed", help="comma-separated variables held fixed while the variable moves (partial regression)"),
         P("min_r2", float, default=0.9,
           help="shift direction keeps only units that the variable (+ --keep-fixed) determine this tightly"),
         P("group", help="with --save: write a direction card into this behavior group"),
         P("member", help="with --save: the member behavior the direction is about"),
         P("cand", help="with --save: card id, starting with D. (e.g. D.L1.red_x)"),
         P("meaning"),
         F("save"),
         P("zero_units", help="comma-separated units (nA,nB) whose entries in the shift vector are set to 0 (e.g. "
                              "other gates a gated shift must not move)")),
    _cmd("regimes", inspect.cmd_regimes, "operating modes, flown as linear controllers",
         P("layer"),
         P("ks", default="2,3,4,6"),
         F("save")),
    _cmd("run", inspect.cmd_run, "any intervention spec (JSON or file)",
         P("spec", required=True),
         P("edit", help="edit ops JSON to apply first"),
         P("group", help="also measure this behavior group's members and neighbors (group_effects)"),
         P("seeds", default="val_rollouts", choices=("screen", "select", "val_rollouts")),
         P("name")),
    _cmd("gap", inspect.cmd_gap, "record an unexplained unit (or, with --group, a member or candidate)",
         P("unit", required=True, help="unit, candidate id, or (with --group) a member name"),
         P("group"),
         P("reason", required=True)),
    _cmd("rulebook", inspect.cmd_rulebook, "rules, gaps, coverage",
         F("show")),
    _cmd("final-eval", inspect.cmd_final_eval_dispatch,
         "frozen rules (or a group's cards with --group) on held-out test data",
         P("group"),
         P("force_reason")),
    _cmd("edit-screen", edits.cmd_edit_screen, "candidate edits for a request",
         P("target", required=True, help="action name (discrete) or action dimension name (continuous)"),
         P("direction", default="decrease", choices=("decrease", "increase")),
         P("metric", help="episode metric to move (default share_<target> or mean_<target>; or a task METRICS name)"),
         P("scales", default="0.8,0.6")),
    _cmd("edit-check", edits.cmd_edit_check, "confirm an edit; --save to keep it (with --group: step 8 from plan.yaml)",
         P("group", help="step 8: check groups/<group>/edits/<name>/ (request.yaml + plan.yaml)"),
         P("force_reason"),
         P("ops", help="edit ops JSON or file (whole-network mode)"),
         P("target"),
         P("direction", default="decrease", choices=("decrease", "increase")),
         P("metric"),
         P("goal", float, default=0.2, help="required relative change of the metric"),
         P("random", int, default=10),
         P("name", default="edit"),
         F("save")),
    _cmd("edit-undo", edits.cmd_edit_undo, "restore and verify",
         P("name", required=True),
         P("group", help="undo groups/<group>/edits/<name> (a group edit's layer.json, checked but not accepted) "
                         "against the version it was checked on; an accepted layer is undone with disable / revert")),
    _grp("group-check", "step 1: validate group.yaml",
         P("confirmed_by", choices=("user", "assumed"),
           help="the user confirmed group.yaml (or 'assumed' if unattended)")),
    _grp("localize", "step 2: candidates for every member (singles + coupled sets) vs nulls",
         P("layers", help="comma-separated (default: all hidden layers)"),
         P("top", int, default=10, help="units per member per layer sent to rollouts after the pre-screen"),
         P("null", int, default=12, help="random units per member per layer for the null"),
         P("null_sets", int, default=6, help="random sets per size for the set null"),
         P("min_corr", float, default=0.8, help="correlation for coupled-set clusters"),
         P("max_sets", int, default=4, help="coupled sets per member per layer"),
         P("states", int, default=1500, help="in-scope states used by the pre-screen")),
    _grp("subsets", "step 2b: subsets by shared candidates"),
    _grp("set-type", "step 3 for a coupled set: OR / AND / additive",
         P("member", required=True),
         P("cand", required=True, help="e.g. L1.n3+n7+n9"),
         P("fires_when", help="optional condition for when the set's mean activation is high"),
         P("meaning"),
         F("save"),
         F("replace", help="overwrite the card's rule even if the earlier one scored better")),
    _grp("design-unit", "step 3 for a new unit (add_unit): detector vs the intended condition, no rollouts",
         P("name", required=True, help="the new unit's name (card U.<name>)"),
         P("spec", required=True,
           help="the add_unit op as JSON or a file: layer, detector, action, amount (default amount)"),
         P("intended", required=True,
           help="where the unit should be on, in adapter variables (e.g. 'holding == 1 and grip_x > 0')"),
         P("member", help="the member behavior the unit is for (default: the group's only member)"),
         P("meaning"),
         F("save", help="write cards/U.<name>.yaml (kind new_unit)"),
         P("reuse_scope", help="reuse before adding: also look for an existing unit that detects --intended among the "
                               "states where this condition holds (the whole bank and the members' scopes are "
                               "always checked)")),
    _grp("coupling", "step 4: what else a candidate touches",
         P("cand", required=True),
         P("null", int, default=12),
         P("comp_episodes", int, default=5)),
    _grp("sensitivity", "step 5: dose curve, safe range, efficiency",
         P("cand", required=True),
         P("op", choices=("scale", "bias", "shift", "add_unit", "flip_input"),
           help="kind of edit (default: scale for units, shift for directions, add_unit for new units, "
                "flip_input for input cards I.<input>, which it creates for a 0/1 input)"),
         P("grid", help="values to try (scale default 1.2,0.9,0.8,0.6,0.4; flip_input default 0,0.25,0.5,0.75,1; "
                        "bias/shift/add_unit: required)"),
         P("gate", help="shift only: a unit/input of the same layer that gates the shift (e.g. a 0/1 input such as holding)"),
         P("redefines", help="comma list of outcome names and/or 'return' that the request says change meaning "
                             "(e.g. wrong_bin,return): the safe range doesn't gate exactly these; list the same "
                             "names in request.yaml redefines"),
         P("outputs", help="comma-separated output names (default: targets of the members it drives)")),
    _grp("group-rulebook", "checkpoint A: assemble and check the group rulebook"),
    _grp("request-check", "step 6: validate edits/<name>/request.yaml",
         P("name", required=True)),
    _grp("plan-check", "step 7: validate edits/<name>/plan.yaml",
         P("name", required=True),
         P("approved_by", choices=("user", "assumed"))),
    # the help text is the original CLI's (tests/test_ops.py compares it); edit-accept now appends the edit to the
    # run's stack as a layer (armedit.versions), which becomes the active version
    _grp("edit-accept", "make a checked edit the new base (stacked edits)",
         P("name", required=True)),
    _grp("status", "where the group is and what to do next"),
    _grp("verdict", "close a unit candidate as a failure mode (switching it off only breaks the task)",
         P("cand", required=True, help="the candidate id, e.g. L1.n130"),
         P("kind", required=True, choices=("failure_mode",),
           help="failure_mode: its switch-off moves the member only by breaking the task (success falls); not an edit handle"),
         P("reason", required=True, help="the evidence, e.g. 'off in scope: success -0.5, place_dx +3.6 cm'"),
         P("member", help="comma-separated members it was a candidate for (default: all it was localized for)")),
    # versions (docs/superpowers/specs/2026-12-11-armedit-versioning-design.md): accepted edits as layers
    _cmd("history", ver.cmd_history, "the run's stack of edit layers: request, verdict, enabled, verified_on; the "
                                     "active version"),
    _cmd("show", ver.cmd_show, "one edit layer: request, ops, verdict, touched weights, direction-file provenance",
         P("edit", required=True, help="layer id (e-..., or a unique prefix)")),
    _cmd("diff", ver.cmd_diff, "layers added/removed between two versions and the weight tensors that differ",
         P("from", required=True, help="version id (v-...)"),
         P("to", help="version id (default: the active version)")),
    _cmd("enable", ver.cmd_enable, "turn an edit layer on (the active version changes; later layers may become "
                                   "unverified)",
         P("edit", required=True, help="layer id (e-..., or a unique prefix)")),
    _cmd("disable", ver.cmd_disable, "turn an edit layer off (refused while enabled later layers need a unit it "
                                     "adds; later layers become unverified)",
         P("edit", required=True, help="layer id (e-..., or a unique prefix)")),
    _cmd("revert", ver.cmd_revert, "turn off an edit layer and every later layer (back to the state before it)",
         P("edit", required=True, help="layer id (e-..., or a unique prefix)")),
    _cmd("checkout", ver.cmd_checkout, "make an earlier version (a prefix of the stack) active",
         P("version", required=True, help="version id (v-...): `history` lists the stack's versions")),
    _cmd("verify", ver.cmd_verify, "re-run a layer's edit-check on the layers below it now; on pass it is verified "
                                   "on the active version",
         P("edit", required=True, help="layer id (e-..., or a unique prefix)"),
         P("random", int, default=10, help="random edits of the same shape (as edit-check)")),
    _cmd("merge", ver.cmd_merge, "write the active version as one weights file (a merged edit) + <file>.manifest.json",
         P("out", required=True, help="the weights file to write"),
         P("force_reason", help="merge although enabled layers are unverified (recorded in the manifest)")),
]

COMMANDS: dict[str, Command] = {c.name: c for c in _TABLE}


def option(p: Param) -> str:
    return "--" + p.name.replace("_", "-")


def default_argv(name, task, kwargs):
    """The CLI-style argument list logged for a programmatic call."""
    out = [name, "--task", str(task)]
    for k, v in kwargs.items():
        if v is True:
            out.append(option(Param(k)))
        elif v not in (None, False):
            out += [option(Param(k)), str(v)]
    return out


def make_args(cmd: Command, kwargs: dict) -> SimpleNamespace:
    known = {p.name for p in cmd.params}
    bad = sorted(set(kwargs) - known)
    if bad:
        raise TypeError(f"{cmd.name}: unknown parameter(s) {bad}; known: {sorted(known)}")
    vals = {}
    for p in cmd.params:
        v = kwargs.get(p.name, p.default)
        if p.required and v is None:
            raise TypeError(f"{cmd.name}: parameter {p.name!r} is required ({option(p)})")
        if v is not None and p.choices and v not in p.choices:
            raise ValueError(f"{cmd.name}: {p.name}={v!r} is not one of {p.choices}")
        if v is not None and not p.flag and p.type in (int, float) and not isinstance(v, bool):
            v = p.type(v)
        vals[p.name] = bool(v) if p.flag else v
    return SimpleNamespace(**vals)


def run_op(name: str, task, workspace, /, *, run=None, argv=None, **kwargs) -> dict:
    """Run one command and return its result. `task`: registry name ("so100/sort") or adapter path. The run folder
    is the workspace's (runs/<robot>/<task>) unless `run` names one; the run's active version (accepted edit layers,
    armedit.versions) is what the call loads (ctx["version"], Task.base). The result is saved to results/<cmd>[-target].json and logged to log.jsonl. A
    refusal (checkpoint gate and similar) raises OpRefused, a SystemExit carrying the refusal message.

    Relative `file` paths stored in run files (plan.yaml `vector: {file: runs/...}`, cards' direction_file) are
    read from ctx["root"]: the workspace root in the workspace's run folder; with an explicit `run`, the current
    folder (the compatibility path). The process's current folder is never changed.

    Not thread-safe: one call at a time per process. The weights a call loads are no longer process-global (no
    environment variable: the active version's file is the call's own Task.base, passed explicitly to its rollout
    workers), but a call still sets the module global behavior.ABSOLUTE (absolute-change behaviors of a group) and
    sys.modules entries for adapter files, so overlapping calls on different groups could compute the wrong
    effects."""
    if name not in COMMANDS:
        raise KeyError(f"unknown command {name!r}; commands: {', '.join(COMMANDS)}")
    cmd = COMMANDS[name]
    args = make_args(cmd, kwargs)
    ctx = None
    try:
        ctx = context(task, workspace, run, argv if argv is not None else default_argv(name, task, kwargs))
        return cmd.fn(ctx, args)
    except OpRefused:
        raise
    except SystemExit as e:
        if e.code in (None, 0):
            raise
        raise OpRefused(e.code) from None
    finally:
        if ctx is not None and "runner" in ctx:
            ctx["runner"].close()
            ctx["runner"].db.close()
