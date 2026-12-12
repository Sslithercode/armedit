"""Analysis commands (unchanged from the original research CLI): setup, survey, profile, check-rule, split-jobs,
groups, check-group, trace, probe, regimes, run, gap, rulebook, final-eval. Each takes (ctx, args) and returns the result
that `emit` saved."""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from .. import analysis, bank, checks, rollouts, structure, workflow
from ..conditions import eval_condition, mcc, variable_values
from ..policy import describe
from ..rulebook import Rulebook
from .context import emit, parse_unit, runner, seeds, survey_path, trim, wf


def cmd_setup(ctx, args):
    task, rd = ctx["task"], ctx["run"]
    r = runner(ctx)
    pol = r.base
    if args.extra_val_episodes and (rd / "bank" / "train.npz").exists():
        # one-time top-up of an existing bank: only the extra val states, nothing else re-runs
        return emit(ctx, "setup", {"val_extra": bank.top_up_val(r, rd, args.extra_val_episodes)}, "val_extra")
    if not (rd / "thresholds.yaml").exists():
        shutil.copy(checks.DEFAULTS, rd / "thresholds.yaml")
    base_screen, base_val = r.stats(seeds(ctx, "screen")), r.stats(seeds(ctx, "val_rollouts"))
    out = {"task": task.name, "description": task.description, "model": describe(pol),
           "baseline_screen_rollouts": trim(base_screen), "baseline_val_rollouts": trim(base_val)}
    if not args.no_bank:
        out["state_bank"] = bank.build(r, rd)
        train = bank.load(rd, "train")["obs"]
        rng = np.random.default_rng(0)
        out["null_baselines"] = {}
        _, acts, _ = analysis.forward(pol, train)
        for layer in pol.hidden_names:
            nb = analysis.null_state_scores(pol, train, layer, task.variables)
            live = analysis.live_units(acts, layer)
            pick = rng.choice(live, min(args.null_units, len(live)), replace=False)
            st = r.many(seeds(ctx, "screen"), [checks.zero(layer, [int(j)]) for j in pick])
            drops = [base_screen["mean_return"] - s["mean_return"] for s in st]
            nb.update(live_units=int(len(live)), dead_units=int(acts[layer].shape[1] - len(live)),
                      random_unit_rollout_drop={"mean": round(float(np.mean(drops)), 1),
                                                "p90": round(float(np.percentile(drops, 90)), 1),
                                                "max": round(float(np.max(drops)), 1)})
            out["null_baselines"][layer] = nb
    if args.extra_val_episodes and not args.no_bank:
        out["val_extra"] = bank.top_up_val(r, rd, args.extra_val_episodes)
    (rd / "setup.json").write_text(json.dumps(out, indent=1, default=float))
    notes = rd / "notes.md"
    if not notes.exists():
        notes.write_text(f"# {task.name}: lab notebook\n\nDescription: {task.description}\n\n")
    return emit(ctx, "setup", out)


def cmd_survey(ctx, args):
    task, rd, T = ctx["task"], ctx["run"], ctx["T"]
    r = runner(ctx)
    pol = r.base
    train = bank.load(rd, "train")["obs"]
    layers = pol.hidden_names if args.layer == "all" else [args.layer or pol.hidden_names[-1]]
    s = seeds(ctx, "screen")
    base = r.stats(s)
    prev = json.loads(survey_path(ctx).read_text()) if survey_path(ctx).exists() else {"units": []}
    units = [u for u in prev["units"] if u["unit"].split(".")[0] not in layers]
    summary = {"baseline": round(base["mean_return"], 1)}
    for layer in layers:
        scores, active, live = analysis.unit_scores(pol, train, layer, task.variables)
        order = sorted(scores, key=lambda j: -scores[j])
        roll = order if len(order) <= args.max_units else order[:args.max_units]
        st = r.many(s, [checks.zero(layer, [j]) for j in roll])
        rows = []
        for j, x in zip(roll, st):
            drop = base["mean_return"] - x["mean_return"]
            dmg = (x["mean_return"] < task.success_return) if task.success_return is not None else \
                (drop >= T["min_drop_frac"] * abs(base["mean_return"]))
            rows.append({"unit": f"{layer}.n{j}", "drop": round(drop, 1), "off_return": round(x["mean_return"], 1),
                         "state_score": round(scores[j], 4), "active_frac": round(float(active[j]), 3), "damaging": bool(dmg),
                         **{k: round(v, 3) for k, v in x.items() if k.startswith("outcome_")}})
        rows.sort(key=lambda u: -u["drop"])
        units += rows
        drops = np.clip([u["drop"] for u in rows], 0, None)
        srt = np.sort(drops)[::-1]
        rank = lambda a: np.argsort(np.argsort(a))
        summary[layer] = {"live": len(live), "rolled_out": len(roll), "damaging": sum(u["damaging"] for u in rows),
                          "damage_share_top10": round(float(srt[:10].sum() / max(srt.sum(), 1e-9)), 3),
                          "state_score_vs_damage_rank_corr": round(float(np.corrcoef(rank([u["state_score"] for u in rows]), rank(drops))[0, 1]), 3) if len(rows) > 2 else None,
                          "top": [{k: u[k] for k in ("unit", "drop", "off_return", "active_frac")} for u in rows[:args.top]]}
    survey_path(ctx).write_text(json.dumps({"baseline": base["mean_return"], "units": units}, indent=1))
    return emit(ctx, "survey", summary, args.layer or "")


def cmd_profile(ctx, args):
    task, rd = ctx["task"], ctx["run"]
    from armedit.policy import MLPPolicy  # noqa: F401
    pol = task.load_policy()
    layer, j = parse_unit(args.unit)
    out = analysis.profile(pol, layer, j, bank.load(rd, "train")["obs"], bank.load(rd, "val")["obs"],
                           task.variables, task.actions, ctx["T"]["tonic_frac"])
    if survey_path(ctx).exists():
        hit = [u for u in json.loads(survey_path(ctx).read_text())["units"] if u["unit"] == args.unit]
        if hit:
            out["survey"] = hit[0]
    out["next"] = ("tonic: armedit check-rule --task ... --unit {u} --tonic --strength '<suggested_strength.formula>'" if out["tonic"]
                   else "armedit check-rule --task ... --unit {u} --fires-when '<condition>' (use suggested_fires_when or your own)").format(u=args.unit)
    return emit(ctx, "profile", out, args.unit)


def cmd_check_rule(ctx, args):
    if args.group:
        if not args.member:
            sys.exit("--group needs --member (the behavior whose metric the rule is about)")
        return emit(ctx, "check-rule", workflow.check_mechanism(ctx, args), f"{args.group}-{args.member}-{args.unit}")
    task, rd, T = ctx["task"], ctx["run"], ctx["T"]
    r = runner(ctx)
    layer, j = parse_unit(args.unit)
    val = bank.load(rd, "val")["obs"]
    train = bank.load(rd, "train")["obs"]
    _, acts, _ = analysis.forward(r.base, train)
    thr = analysis.fire_threshold(acts[layer][:, j])
    res = checks.check_unit_rule(r, layer, j, val, seeds(ctx, "val_rollouts"), T, fires_when=args.fires_when,
                                 matters_when=args.matters_when, strength=args.strength, threshold=thr, tonic=args.tonic)
    typical = float(acts[layer][:, j][acts[layer][:, j] > thr].mean()) if (acts[layer][:, j] > thr).any() else 0.0
    push = analysis.readout_push(r.base, layer, j, typical, task.actions)
    effect = None
    if push:
        big = max(abs(v) for v in push.values()) or 1.0
        effect = {a: ("+" if v > 0 else "-") for a, v in push.items() if abs(v) >= args.effect_min * big}
    res["effect"], res["push"] = effect, push
    if args.save:
        book = Rulebook(rd)
        kind = "tonic" if args.tonic else ("multi_job" if args.matters_when or (args.fires_when and " or " in args.fires_when) else "neuron")
        rule = {"id": book.id_for(layer, [f"n{j}"]), "kind": kind, "units": {"layer": layer, "basis": [f"n{j}"]},
                "fires_when": "always" if args.tonic else args.fires_when}
        if args.matters_when:
            rule["matters_when"] = args.matters_when
        if args.tonic:
            rule["strength"] = args.strength
        if args.meaning:
            rule["meaning"] = args.meaning
        rule.update(fire_threshold=round(thr, 4), effect=effect, push=push,
                    verified={**{k: v for k, v in res.items() if k not in ("effect", "push")},
                              "split": "val states, val rollouts"})
        res["saved_as"] = book.upsert(rule)
    return emit(ctx, "check-rule", res, args.unit)


def cmd_split_jobs(ctx, args):
    rd = ctx["run"]
    layer, j = parse_unit(args.unit)
    out = structure.split_jobs(runner(ctx), layer, j, bank.load(rd, "train")["obs"], bank.load(rd, "val")["obs"],
                               seeds(ctx, "val_rollouts"))
    return emit(ctx, "split-jobs", out, args.unit)


def cmd_groups(ctx, args):
    rd, T = ctx["run"], ctx["T"]
    r = runner(ctx)
    train = bank.load(rd, "train")["obs"]
    layer = args.layer or r.base.hidden_names[0]
    cands = structure.correlated_clusters(r.base, train, layer, args.min_corr)
    rows = []
    for c in cands:
        g = checks.check_group(r, layer, c["members"], seeds(ctx, "screen"), T)
        rows.append({"members": c["members"], "mean_corr": c["mean_corr"], **{k: g[k] for k in ("joint_drop", "sum_single_drops", "superadditive_ratio")},
                     "candidate": g["passed"]})
    rows.sort(key=lambda x: -x["joint_drop"])
    out = {"layer": layer, "clusters": len(rows), "candidates": [x for x in rows if x["candidate"]], "top": rows[:8],
           "next": "verify a candidate on val seeds: armedit check-group --task ... --layer L --units a,b,c --save"}
    return emit(ctx, "groups", out, layer)


def cmd_check_group(ctx, args):
    rd, T, task = ctx["run"], ctx["T"], ctx["task"]
    r = runner(ctx)
    members = [int(x) for x in args.units.split(",")]
    g = checks.check_group(r, args.layer, members, seeds(ctx, "val_rollouts"), T)
    g["encodes"] = structure.describe_group(r.base, args.layer, members, bank.load(rd, "train")["obs"], task.variables)
    if args.save and g["passed"]:
        book = Rulebook(rd)
        basis = [f"n{m}" for m in members]
        g["saved_as"] = book.upsert({"id": book.id_for(args.layer, basis), "kind": "group",
                                     "units": {"layer": args.layer, "basis": basis},
                                     "fires_when": "group mean activation correlates with " + ", ".join(f"{k} {v:+.2f}" for k, v in g["encodes"].items()),
                                     **({"meaning": args.meaning} if args.meaning else {}),
                                     "verified": {**g, "split": "val rollouts"}})
    return emit(ctx, "check-group", g, f"{args.layer}-{len(members)}")


def cmd_trace(ctx, args):
    pol = ctx["task"].load_policy()
    layer, j = parse_unit(args.unit)
    return emit(ctx, "trace", structure.trace(pol, layer, j, bank.load(ctx["run"], "train")["obs"], variables=ctx["task"].variables), args.unit)


def cmd_probe(ctx, args):
    task, rd = ctx["task"], ctx["run"]
    pol = task.load_policy()
    keep_fixed = [k.strip() for k in args.keep_fixed.split(",")] if args.keep_fixed else None
    if keep_fixed:
        # refuse a bad entry (unknown name, anything that isn't + - * / arithmetic) before any work
        from ..expressions import compile_expr, quantities
        table = quantities(task.variables, task.inputs)
        for k in keep_fixed:
            if k not in table:
                try:
                    compile_expr(k, table)
                except ValueError as ex:
                    sys.exit(f"--keep-fixed: {ex}")
    layer = args.layer or pol.hidden_names[-1]
    zero_units = _zero_units(task, pol, layer, getattr(args, "zero_units", None))
    try:        # --variable: a task variable or a condition over them; anything else is refused with the variables
        out = analysis.probe(pol, bank.load(rd, "train")["obs"], bank.load(rd, "val")["obs"], task.variables,
                             layer, args.variable, scope=args.scope, min_r2=args.min_r2,
                             keep_fixed=keep_fixed, inputs=list(task.inputs),
                             **({"zero_units": zero_units} if zero_units else {}))
    except ValueError as ex:
        sys.exit(f"probe: {ex}")
    spec = out.pop("direction_spec")
    shift = out.pop("shift_vector")
    (rd / "results").mkdir(exist_ok=True)
    # one file per probe setting: probes of one variable with another scope / keep-fixed / min_r2 don't overwrite it
    # a condition as the variable: a file-name-safe name, the condition itself in the settings hash
    vname = re.sub(r"[^\w.-]+", "_", args.variable).strip("_")
    settings = json.dumps([args.scope, keep_fixed, args.min_r2] + ([zero_units] if zero_units else [])
                          + ([args.variable] if vname != args.variable else []))
    tag = f"{out['layer']}-{vname}-{hashlib.sha1(settings.encode()).hexdigest()[:8]}"
    out["settings"] = {"scope": args.scope, "keep_fixed": keep_fixed, "min_r2": args.min_r2,
                       **({"zero_units": zero_units} if zero_units else {}), "tag": tag}
    if zero_units:
        out["zero_units"] = zero_units
    (rd / "results" / f"direction-{tag}.json").write_text(json.dumps(spec))
    (rd / "results" / f"shift-{tag}.json").write_text(json.dumps(shift))
    out["direction_spec_file"] = str(rd / "results" / f"direction-{tag}.json")
    out["shift_vector_file"] = str(rd / "results" / f"shift-{tag}.json")
    nm_ = lambda i: task.inputs[i] if out["layer"] == "input" and i < len(task.inputs) else f"n{i}"
    out["shift_vector_top"] = {nm_(i): {"per_unit": round(shift["vector_all"][i], 4), "r2": round(shift["r2"][i], 3),
                                        "kept": shift["vector"][i] != 0.0}
                               for i in sorted(range(len(shift["r2"])), key=lambda i: -abs(shift["vector_all"][i]))[:10]}
    full, kept = np.linalg.norm(shift["vector_all"]), np.linalg.norm(shift["vector"])
    if full > 0:
        out["kept_norm_frac"] = round(float(kept / full), 4)
        lim = float(ctx["T"].get("probe_kept_min_frac", 0.1))
        if kept < lim * full:
            out["hint"] = (f"the kept units (R^2 >= --min-r2 {args.min_r2}: {out.get('shift_units_kept', '?')} units) "
                           f"carry {kept / full:.0%} (< {lim:.0%}) of the shift vector, so a shift along it moves almost "
                           f"nothing: lower --min-r2 (e.g. --min-r2 0 on hidden layers, where units are rarely "
                           f"determined by the variables alone)")
    if args.save:
        if not (args.group and args.member and args.cand):
            sys.exit("--save needs --group, --member and --cand (e.g. D.L1.red_x)")
        from armedit import behavior as B
        gdir = B.group_dir(rd, args.group)
        cdir = gdir / "directions"
        cdir.mkdir(exist_ok=True)
        f = cdir / f"{args.cand}.json"
        f.write_text(json.dumps(shift))
        card = B.load_card(gdir, args.cand) or {"id": args.cand}
        card.update(kind="direction", direction_layer=out["layer"], layer=out["layer"], variable=args.variable,
                    scope=args.scope, direction_file=_stored_path(f, ctx.get("root")))
        if keep_fixed:
            card["keep_fixed"] = keep_fixed
        if zero_units:
            card["zero_units"] = zero_units
        mech = card.get("mechanism") or {}
        mech[args.member] = {"kind": "direction", "meaning": args.meaning,
                             "verified": bool(out["used_beyond_random"]),
                             "checks": {k: out[k] for k in ("probe", "metric", "best_single_neuron", "best_single_score",
                                                           "stored_as_direction", "remove_direction_score",
                                                           "remove_random_direction_score", "used_beyond_random", "null_kind", "states")}}
        card["mechanism"] = mech
        card.setdefault("weights", {})["mechanism"] = workflow.policy_hash(pol)
        if ctx.get("version"):
            card.setdefault("version", {})["mechanism"] = ctx["version"]
        B.write_yaml(B.card_path(gdir, args.cand), card)
        out["saved_card"] = str(B.card_path(gdir, args.cand))
        out["saved"] = {"card": args.cand, "direction_file": card["direction_file"]}
    return emit(ctx, "probe", out, tag)


def _zero_units(task, pol, layer, raw):
    """--zero-units "nA,nB" (indices, nK; on the input layer also INPUTS names) -> sorted unit indices of `layer`."""
    if not raw:
        return None
    n = pol.layers[0].in_features if layer == "input" else pol.layers[pol.hidden_names.index(layer) + 1].in_features
    out = set()
    for k in str(raw).split(","):
        k = k.strip()
        if not k:
            continue
        if k.lstrip("-").isdigit():
            i = int(k)
        elif k.startswith("n") and k[1:].isdigit():
            i = int(k[1:])
        elif layer == "input" and k in task.inputs:
            i = task.inputs.index(k)
        else:
            sys.exit(f"--zero-units: unknown unit {k!r} on layer {layer} (use nK or an index"
                     + (", or an input name)" if layer == "input" else ")"))
        if not 0 <= i < n:
            sys.exit(f"--zero-units: unit {k!r} is outside {layer} ({n} units)")
        out.add(i)
    return sorted(out) or None


def _stored_path(f, root):
    """A file path to store in a run file: relative to the workspace root (POSIX separators) when there is one,
    so the workspace can be moved or shared; absolute otherwise (an explicit run folder, the compatibility path).
    Readers resolve it with edit.at_base(path, ctx["root"])."""
    f = Path(f).resolve()
    if root is not None:
        try:
            return f.relative_to(Path(root).resolve()).as_posix()
        except ValueError:          # outside the workspace (an explicit run folder elsewhere): keep it absolute
            pass
    return str(f)


def cmd_regimes(ctx, args):
    rd, T = ctx["run"], ctx["T"]
    r = runner(ctx)
    layer = args.layer or r.base.hidden_names[-1]
    out = structure.regimes(r, bank.load(rd, "train")["obs"], bank.load(rd, "val")["obs"], layer,
                            [int(k) for k in args.ks.split(",")], seeds(ctx, "val_rollouts"))
    out["passed"] = out["share_by_conditions"] >= T["regime_recovery"]
    if args.save and out["passed"]:
        book = Rulebook(rd)
        for d in out["regimes"]:
            basis = f"on/off pattern cluster {d['regime']} of {out['best_k']}"
            book.upsert({"id": book.id_for(layer, basis), "kind": "regime", "units": {"layer": layer, "basis": basis},
                         "fires_when": d["fires_when"],
                         "verified": {"passed": d["val_mcc"] >= T["activation_mcc"], "condition_val_mcc": d["val_mcc"],
                                      "share_of_states": d["share"], "regime_set_share_of_return": out["share_by_conditions"]}})
    return emit(ctx, "regimes", out, layer)


def cmd_run(ctx, args):
    task, rd = ctx["task"], ctx["run"]
    r = runner(ctx, args.group)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8")) if Path(args.spec).exists() else json.loads(args.spec)
    spec = workflow.resolve_spec(task, r.base, spec, ctx["root"])
    edit_ops = workflow.resolve_ops(task, json.loads(Path(args.edit).read_text(encoding="utf-8")) if Path(args.edit).exists()
                                    else json.loads(args.edit), rd, ctx["root"]) if args.edit else None
    added = [o for o in spec if o.get("op") == "add_unit"]       # add_unit is a weight edit: applied after --edit
    if added:
        spec = [o for o in spec if o.get("op") != "add_unit"]
        edit_ops = (edit_ops or []) + added
    spec = workflow.resolve_unit_gates(r.base, spec, edit_ops)     # "gate": "U.<name>" -> the added unit's columns
    s = seeds(ctx, args.seeds)
    base, new = r.stats(s, None, None), r.stats(s, spec, edit_ops)
    out = {"seeds": args.seeds, "baseline": trim(base), "intervened": trim(new),
           "drop": round(base["mean_return"] - new["mean_return"], 1), "p": rollouts.paired_p(base["returns"], new["returns"])}
    if args.group:
        from armedit import behavior as B
        g = B.load_group(B.group_dir(rd, args.group))
        out["group_effects"] = B._plain(B.effects(base, new, [b["name"] for b in B.behavior_specs(g)]))
    if not edit_ops:
        out["state_effect_val"] = analysis.state_effect(r.base, bank.load(rd, "val")["obs"], spec, task.variables)
    return emit(ctx, "run", out, args.name or "")


def cmd_gap(ctx, args):
    if args.group:
        from armedit import behavior as B
        gdir = B.group_dir(ctx["run"], args.group)
        g = [x for x in B.read_yaml(gdir / "gaps.yaml", []) if x["unit"] != args.unit]
        B.write_yaml(gdir / "gaps.yaml", g + [{"unit": args.unit, "reason": args.reason}])
        if (gdir / "group.yaml").exists():
            workflow._record_cards(gdir, B.load_group(gdir))     # a gap can complete steps 3-5
        return emit(ctx, "gap", {"group": args.group, "unit": args.unit, "reason": args.reason}, args.unit)
    Rulebook(ctx["run"]).add_gap(args.unit, args.reason)
    return emit(ctx, "gap", {"unit": args.unit, "reason": args.reason}, args.unit)


def cmd_rulebook(ctx, args):
    book = Rulebook(ctx["run"])
    rules = book.rules()
    out = {"rules": len(rules), "verified": len(book.passed()),
           "by_kind": {k: sum(r["kind"] == k and r["verified"].get("passed", False) for r in rules)
                       for k in sorted({r["kind"] for r in rules})},
           "coverage": book.coverage(survey_path(ctx)), "gaps": book.gaps()}
    if args.show:
        out["list"] = [f"{r['id']} {r['kind']} {r['units']['layer']}.{'+'.join(r['units']['basis']) if isinstance(r['units']['basis'], list) else r['units']['basis']}"
                       f" {'PASS' if r['verified'].get('passed') else 'fail'}: {r.get('fires_when')} -> {r.get('effect')}"
                       for r in rules]
    return emit(ctx, "rulebook", out)


def cmd_final_eval(ctx, args):
    task, rd, T = ctx["task"], ctx["run"], ctx["T"]
    r = runner(ctx)
    test = bank.load(rd, "test", allow_test=True)["obs"]
    train = bank.load(rd, "train")["obs"]
    s = seeds(ctx, "test_rollouts")
    book = Rulebook(rd)
    rows = []
    regimes = [x for x in book.passed() if x["kind"] == "regime"]
    for rule in book.passed():
        b = rule["units"]["basis"]
        if rule["kind"] in ("neuron", "multi_job", "tonic"):
            layer, j = rule["units"]["layer"], int(b[0][1:])
            res = checks.check_unit_rule(r, layer, j, test, s, T, fires_when=rule.get("fires_when") if rule["kind"] != "tonic" else None,
                                         matters_when=rule.get("matters_when"), strength=rule.get("strength"),
                                         threshold=rule.get("fire_threshold"), tonic=rule["kind"] == "tonic")
        elif rule["kind"] == "group":
            res = checks.check_group(r, rule["units"]["layer"], [int(x[1:]) for x in b], s, T)
        else:
            continue
        rule["held_out"] = {k: v for k, v in res.items() if k != "singles"}
        book.upsert(rule)
        rows.append({"id": rule["id"], "passed": res["passed"], "failed": res.get("failed", [])})
    if regimes:
        layer = regimes[0]["units"]["layer"]
        k = int(regimes[0]["units"]["basis"].split(" of ")[1])
        ctrl, _ = structure.fit_regimes(r.base, train, layer, k)
        lab = ctrl.assign(test)
        conds = [None] * k
        for rule in regimes:
            i = int(rule["units"]["basis"].split("cluster ")[1].split(" ")[0])
            conds[i] = rule["fires_when"]
            m = mcc(eval_condition(rule["fires_when"], variable_values(test, task.variables)), lab == i)
            rule["held_out"] = {"passed": m >= T["activation_mcc"], "mcc": round(m, 3)}
            book.upsert(rule)
            rows.append({"id": rule["id"], "passed": rule["held_out"]["passed"]})
        net = r.stats(s)["mean_return"]
        rows.append({"regime_set_flown_share": round(structure.fly(task, ctrl, s, conds) / net, 3)})
    n = [x for x in rows if "id" in x]
    return emit(ctx, "final-eval", {"passed": sum(x["passed"] for x in n), "of": len(n), "rows": rows,
                             "network_test_return": round(r.stats(s)["mean_return"], 1)})


def cmd_final_eval_dispatch(ctx, args):
    if getattr(args, "group", None):
        return wf(workflow.group_final_eval, "final-eval")(ctx, args)
    return cmd_final_eval(ctx, args)
