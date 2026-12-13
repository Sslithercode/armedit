"""Whole-network edit commands (unchanged from the original research CLI): edit-screen, edit-check (with
--group: step 8 of the behavior-group workflow), edit-undo."""

import copy
import json
import sys
from pathlib import Path

import numpy as np

from .. import analysis, bank, edit, sideeffects, workflow
from .. import behavior as B
from ..policy import load_torch, save_torch
from ..rulebook import Rulebook
from .context import emit, runner, seeds, wf


def _target(ctx, args):
    task = ctx["task"]
    t = task.actions.index(args.target)
    metric = args.metric or (f"share_{args.target}" if task_discrete(ctx) else f"mean_{args.target}")
    return t, metric


def task_discrete(ctx):
    return runner(ctx).base.discrete


def _ok(new, base, T):
    bad = [k for k in base if k.startswith("outcome_") and k not in ("outcome_rest", "outcome_success")]
    rise = max([new.get(k, 0) - base.get(k, 0) for k in bad], default=0)
    return new["mean_return"] >= T["edit_return_frac"] * base["mean_return"] and rise <= T["edit_max_outcome_rise"]


def _change(new, base, metric, direction):
    b, n = base[metric], new[metric]
    rel = (n - b) / (abs(b) if abs(b) > 1e-9 else 1.0)
    return -rel if direction == "decrease" else rel


def cmd_edit_screen(ctx, args):
    task, T = ctx["task"], ctx["T"]
    r = runner(ctx)
    t, metric = _target(ctx, args)
    want_push = "+" if args.direction == "decrease" else "-"   # weaken units that push against the request
    cands = []
    for rule in Rulebook(ctx["run"]).passed():
        if rule["kind"] in ("neuron", "multi_job", "tonic") and rule.get("push") and rule["units"]["layer"] == r.base.hidden_names[-1]:
            p = rule["push"].get(args.target)
            if p is not None and (p > 0) == (want_push == "+"):
                cands.append((rule["id"], int(rule["units"]["basis"][0][1:]), abs(p)))
    s = seeds(ctx, "select")
    base = r.stats(s)
    layer = r.base.hidden_names[-1]
    rows = []
    scales = [float(x) for x in args.scales.split(",")]
    for rid, j, p in sorted(cands, key=lambda c: -c[2]):
        for sc in scales:
            ops = [{"op": "scale_out", "layer": layer, "unit": j, "output": t, "scale": sc}]
            st = r.stats(s, None, ops)
            rows.append({"rule": rid, "unit": f"{layer}.n{j}", "scale": sc, "push": round(p, 3),
                         "target_change": round(_change(st, base, metric, args.direction), 3),
                         "return_frac": round(st["mean_return"] / base["mean_return"], 3), "safe": _ok(st, base, T),
                         **{k: round(v, 3) for k, v in st.items() if k.startswith("outcome_")}, "ops": ops})
    rows.sort(key=lambda x: (not x["safe"], -x["target_change"]))
    return emit(ctx, "edit-screen", {"request": f"{args.direction} {metric}", "baseline_metric": round(base[metric], 4),
                              "candidates": rows,
                              "next": "combine safe ops and confirm: armedit edit-check --task ... --ops '<json list>' --target ... --save"},
         f"{args.target}-{args.direction}")


def refuse_unitless_ops(ops):
    """Whole-network edit-check builds its random edits by moving each op to another live unit of the same layer and
    checks side effects against the whole-network rulebook; add_unit, shift and flip_input ops have no unit to move, so
    it refuses them. Step 8 (edit-check --group) handles them: random action vectors / random directions of the same
    norm / the other 0/1 inputs flipped, and the new unit's own detector check."""
    bad = sorted({o.get("op") for o in ops or [] if o.get("op") in ("add_unit", "shift", "flip_input")})
    if bad:
        sys.exit(json.dumps({"refused": True, "ops": bad,
                             "why": "whole-network edit-check (--ops, no --group) only handles unit ops (scale_out, "
                                    "scale_unit, bias): its random edits move each op to another unit, and add_unit / "
                                    "shift / flip_input ops have none",
                             "how": "use the behavior-group workflow: put the ops in groups/<g>/edits/<name>/plan.yaml "
                                    "and run `edit-check --group <g> --name <name>` (random action vectors / directions "
                                    "of the same norm / other 0/1 inputs flipped; new units' detectors re-checked); "
                                    "`run --edit` tries them freely"}))


def cmd_edit_check(ctx, args):
    if args.group:
        return wf(workflow.edit_check, "edit-check")(ctx, args)
    if not args.ops or not args.target:
        sys.exit("edit-check needs --group G --name N (step 8), or --ops and --target (whole-network mode)")
    raw_ops = json.loads(Path(args.ops).read_text()) if Path(args.ops).exists() else json.loads(args.ops)
    refuse_unitless_ops(raw_ops)
    task, rd, T = ctx["task"], ctx["run"], ctx["T"]
    r = runner(ctx)
    t, metric = _target(ctx, args)
    ops = workflow.resolve_ops(task, raw_ops, rd, ctx["root"])
    s = seeds(ctx, "val_rollouts")
    base, new = r.stats(s), r.stats(s, None, ops)
    change = _change(new, base, metric, args.direction)
    out = {"ops": ops, "target_metric": metric, "original": round(base[metric], 4), "edited": round(new[metric], 4),
           "target_change": round(change, 3), "goal": args.goal,
           "return_frac": round(new["mean_return"] / base["mean_return"], 3), "safe": _ok(new, base, T),
           "outcomes_original": {k: v for k, v in base.items() if k.startswith("outcome_")},
           "outcomes_edited": {k: v for k, v in new.items() if k.startswith("outcome_")}}
    # random edits of the same size on non-rule units
    train = bank.load(rd, "train")["obs"]
    _, acts, _ = analysis.forward(r.base, train)
    layer = ops[0]["layer"]
    used = {o["unit"] for o in ops}
    pool = np.setdiff1d(analysis.live_units(acts, layer), list(used))
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(args.random):
        units = rng.choice(pool, len(ops), replace=False)
        rops = [dict(o, unit=int(u)) for o, u in zip(ops, units)]
        st = r.stats(s, None, rops)
        rand.append({"change": round(_change(st, base, metric, args.direction), 3), "safe": _ok(st, base, T)})
    safe_r = [x["change"] for x in rand if x["safe"]]
    out["random_edits"] = {"n": len(rand), "safe": len(safe_r), "best_safe_change": max(safe_r, default=None),
                           "rule_edit_beats_all_safe_random": bool(change > max(safe_r, default=-1e9))}
    edited, log = edit.apply(r.base, ops)
    val = bank.load(rd, "val")["obs"]
    rows, overall = sideeffects.check(r.base, edited, Rulebook(rd).passed(), val, task.variables, task.actions,
                                      {"target": t, "direction": args.direction}, T)
    out["side_effects"] = {"overall": overall, "description_preserved": f"{sum('fires_when' not in x['failed'] and 'effect' not in x['failed'] for x in rows)}/{len(rows)}",
                           "behavior_preserved": f"{sum('behavior' not in x['failed'] for x in rows)}/{len(rows)}",
                           "failing": [x for x in rows if x["failed"]],
                           "untouched_rules": [x["id"] for x in rows if "changed" in x and x["changed"] < 0.01]}
    out["undo_exact"] = edit.identical(edit.undo(edited, log), r.base)
    out["passed"] = bool(change >= args.goal and out["safe"] and not out["side_effects"]["failing"] and out["undo_exact"])
    if args.save:
        d = rd / "edits" / args.name
        d.mkdir(parents=True, exist_ok=True)
        save_torch(edited, d / "policy_edited.pt")
        (d / "edit_log.json").write_text(json.dumps({"request": f"{args.direction} {metric}", "ops": log, "check": out,
                                                     "side_effect_rows": rows}, indent=1, default=float))
        out["saved_to"] = str(d)
    return emit(ctx, "edit-check", out, args.name)


def _layer_parent_policy(ctx, lay, name):
    """The policy a layer candidate was checked on: the active version, or another version of the current stack
    (rebuilt from the stack). An accepted layer is refused: it is undone with disable / revert."""
    from .. import versions
    parent = lay.get("parent")
    if ctx.get("version") is None:
        raise SystemExit(f"edit-undo: {name} is a layer edit, and this run has no versions (no policy)")
    t = copy.copy(ctx["task"])
    t.base = None
    stack, base = versions.run_base(ctx["run"], t.load_policy)
    lid = versions.edit_id(parent, lay.get("ops") or [])
    x = next((x for x in stack.layers if x["id"] == lid), None)
    if x is not None and not x["enabled"]:
        raise SystemExit(f"edit-undo: {name} is accepted (layer {lid}), and that layer is already disabled: it is not "
                         f"in the active version. `enable --edit {lid}` turns it back on; `revert --edit {lid}` also "
                         f"turns off every layer after it")
    if x is not None:
        raise SystemExit(f"edit-undo: {name} is accepted (layer {lid}); an accepted layer is undone with "
                         f"`disable --edit {lid}` or `revert --edit {lid}` (it and every later layer)")
    if parent == ctx.get("version"):
        return ctx["task"].load_policy()
    try:
        ids = versions.layers_of(ctx["run"], stack, parent)
        if parent not in stack.versions():
            raise ValueError(parent)
        return versions.policy_of(ctx["run"], base, stack, ids)[0]
    except ValueError:
        raise SystemExit(f"edit-undo: {name} was made on {parent}, which is not a version of the current stack "
                         f"(versions: {stack.versions()}; active {ctx.get('version')})") from None


def cmd_edit_undo(ctx, args):
    """Undo a saved edit and check the result is the policy it was made on. An old edit keeps its weights
    (policy_edited.pt, loaded by path, compared with the active version); a layer edit (layer.json: ops on a parent
    version) is rebuilt by applying its ops to that parent, the active version or another version of the current
    stack. With --group: the group edit groups/<group>/edits/<name>/ (edit-check --group --save writes layer.json
    there); an accepted layer is refused (undo it with disable / revert)."""
    d = (B.group_dir(ctx["run"], args.group) if getattr(args, "group", None) else ctx["run"]) / "edits" / args.name
    if not (d / "edit_log.json").exists():
        raise SystemExit(f"edit-undo: {d} has no edit_log.json; run edit-check --save first")
    log = json.loads((d / "edit_log.json").read_text())["ops"]
    current = ctx["task"].load_policy()
    if (d / "policy_edited.pt").exists():
        edited = load_torch(d / "policy_edited.pt")
    elif (d / "layer.json").exists():
        lay = json.loads((d / "layer.json").read_text())
        current = _layer_parent_policy(ctx, lay, args.name)
        edited = edit.apply(current, lay["ops"])[0]
    else:
        raise SystemExit(f"edit-undo: {d} holds neither policy_edited.pt nor layer.json; run edit-check --save first")
    restored = edit.undo(edited, log)
    ok = edit.identical(restored, current)
    if ok:
        save_torch(restored, d / "policy_restored.pt")
    return emit(ctx, "edit-undo", {"restored_matches_original": ok, "saved": str(d / "policy_restored.pt") if ok else None},
                "-".join(x for x in (getattr(args, "group", None), args.name) if x))
