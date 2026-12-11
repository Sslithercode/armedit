"""arm-edit-agent tools. Run `python ae.py <command> --help` for each command's options.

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
    edit-accept      stack an edit: the edited weights become the base for later commands
    status           where the group is, what failed, what to do next, stale cards
    verdict          close a unit candidate as a failure mode (--kind failure_mode): off only by breaking the task
Group steps refuse to run before their prerequisite checkpoint passes, unless --force-reason '<why>'
(logged to decisions.md).

Every command takes --task <adapter.py> and optionally --run <dir> (default runs/<task NAME>).
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from armedit import analysis, bank, checks, edit, rollouts, sideeffects, structure, workflow  # noqa: E402
from armedit.conditions import eval_condition, mcc, variable_values  # noqa: E402
from armedit.policy import describe, load_torch, save_torch  # noqa: E402
from armedit.rulebook import Rulebook  # noqa: E402
from armedit.task import Task, run_dir  # noqa: E402


# ---------------------------------------------------------------- plumbing

def parse_unit(u):
    layer, j = u.split(".n")
    return layer, int(j)


def emit(ctx, command, result, target=""):
    """Print a compact result, save the full one, log the call."""
    rd = ctx["run"]
    (rd / "results").mkdir(exist_ok=True)
    name = f"{command}{'-' + target if target else ''}".replace("/", "_").replace(" ", "")
    (rd / "results" / f"{name}.json").write_text(json.dumps(result, indent=1, default=float))
    with open(rd / "log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "command": command, "args": ctx["argv"],
                            "seconds": round(time.time() - ctx["t0"], 1),
                            "passed": result.get("passed") if isinstance(result, dict) else None}, default=float) + "\n")
    print(json.dumps(result, indent=1, default=float))


def context(args):
    import os
    rd0 = Path(args.run) if args.run else None
    task = Task(args.task)
    rd = run_dir(task, rd0)
    if (rd / "base" / "current.pt").exists():      # stacked edits (edit-accept): later commands use them
        os.environ["ARMEDIT_BASE"] = str((rd / "base" / "current.pt").resolve())
    return {"task": task, "run": rd, "argv": sys.argv[1:], "t0": time.time(), "T": checks.thresholds(rd)}


def runner(ctx, group=None):
    """With a group, every episode also measures the group's members and neighbors."""
    if "runner" not in ctx:
        behaviors = None
        if group:
            from armedit import behavior as B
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


# ---------------------------------------------------------------- commands

def cmd_setup(args):
    ctx = context(args)
    task, rd = ctx["task"], ctx["run"]
    r = runner(ctx)
    pol = r.base
    if args.extra_val_episodes and (rd / "bank" / "train.npz").exists():
        # one-time top-up of an existing bank: only the extra val states, nothing else re-runs
        emit(ctx, "setup", {"val_extra": bank.top_up_val(r, rd, args.extra_val_episodes)}, "val_extra")
        return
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
    emit(ctx, "setup", out)


def cmd_survey(args):
    ctx = context(args)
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
    emit(ctx, "survey", summary, args.layer or "")


def cmd_profile(args):
    ctx = context(args)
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
    out["next"] = ("tonic: ae.py check-rule --unit {u} --tonic --strength '<suggested_strength.formula>'" if out["tonic"]
                   else "ae.py check-rule --unit {u} --fires-when '<condition>' (use suggested_fires_when or your own)").format(u=args.unit)
    emit(ctx, "profile", out, args.unit)


def cmd_check_rule(args):
    if args.group:
        if not args.member:
            sys.exit("--group needs --member (the behavior whose metric the rule is about)")
        ctx = context(args)
        return emit(ctx, "check-rule", workflow.check_mechanism(ctx, args), f"{args.group}-{args.member}-{args.unit}")
    ctx = context(args)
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
    emit(ctx, "check-rule", res, args.unit)


def cmd_split_jobs(args):
    ctx = context(args)
    rd = ctx["run"]
    layer, j = parse_unit(args.unit)
    out = structure.split_jobs(runner(ctx), layer, j, bank.load(rd, "train")["obs"], bank.load(rd, "val")["obs"],
                               seeds(ctx, "val_rollouts"))
    emit(ctx, "split-jobs", out, args.unit)


def cmd_groups(args):
    ctx = context(args)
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
           "next": "verify a candidate on val seeds: ae.py check-group --layer L --units a,b,c --save"}
    emit(ctx, "groups", out, layer)


def cmd_check_group(args):
    ctx = context(args)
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
    emit(ctx, "check-group", g, f"{args.layer}-{len(members)}")


def cmd_trace(args):
    ctx = context(args)
    pol = ctx["task"].load_policy()
    layer, j = parse_unit(args.unit)
    emit(ctx, "trace", structure.trace(pol, layer, j, bank.load(ctx["run"], "train")["obs"], variables=ctx["task"].variables), args.unit)


def cmd_probe(args):
    ctx = context(args)
    task, rd = ctx["task"], ctx["run"]
    pol = task.load_policy()
    out = analysis.probe(pol, bank.load(rd, "train")["obs"], bank.load(rd, "val")["obs"], task.variables,
                         args.layer or pol.hidden_names[-1], args.variable, scope=args.scope, min_r2=args.min_r2,
                         keep_fixed=args.keep_fixed.split(",") if args.keep_fixed else None)
    spec = out.pop("direction_spec")
    shift = out.pop("shift_vector")
    (rd / "results").mkdir(exist_ok=True)
    tag = f"{out['layer']}-{args.variable}" + ("-scoped" if args.scope else "") + ("-partial" if args.keep_fixed else "")
    (rd / "results" / f"direction-{tag}.json").write_text(json.dumps(spec))
    (rd / "results" / f"shift-{tag}.json").write_text(json.dumps(shift))
    out["direction_spec_file"] = str(rd / "results" / f"direction-{tag}.json")
    out["shift_vector_file"] = str(rd / "results" / f"shift-{tag}.json")
    nm_ = lambda i: task.inputs[i] if out["layer"] == "input" and i < len(task.inputs) else f"n{i}"
    out["shift_vector_top"] = {nm_(i): {"per_unit": round(shift["vector_all"][i], 4), "r2": round(shift["r2"][i], 3),
                                        "kept": shift["vector"][i] != 0.0}
                               for i in sorted(range(len(shift["r2"])), key=lambda i: -abs(shift["vector_all"][i]))[:10]}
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
                    scope=args.scope, direction_file=str(f.resolve()))
        mech = card.get("mechanism") or {}
        mech[args.member] = {"kind": "direction", "meaning": args.meaning,
                             "verified": bool(out["used_beyond_random"]),
                             "checks": {k: out[k] for k in ("probe", "metric", "best_single_neuron", "best_single_score",
                                                           "stored_as_direction", "remove_direction_score",
                                                           "remove_random_direction_score", "used_beyond_random", "null_kind", "states")}}
        card["mechanism"] = mech
        card.setdefault("weights", {})["mechanism"] = workflow.policy_hash(pol)
        B.write_yaml(B.card_path(gdir, args.cand), card)
        out["saved_card"] = str(B.card_path(gdir, args.cand))
    emit(ctx, "probe", out, f"{out['layer']}-{args.variable}")


def cmd_regimes(args):
    ctx = context(args)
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
    emit(ctx, "regimes", out, layer)


def cmd_run(args):
    ctx = context(args)
    task, rd = ctx["task"], ctx["run"]
    r = runner(ctx, args.group)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8")) if Path(args.spec).exists() else json.loads(args.spec)
    spec = workflow.resolve_spec(task, r.base, spec)
    edit_ops = workflow.resolve_ops(task, json.loads(Path(args.edit).read_text(encoding="utf-8")) if Path(args.edit).exists()
                                    else json.loads(args.edit), rd) if args.edit else None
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
    emit(ctx, "run", out, args.name or "")


def cmd_gap(args):
    ctx = context(args)
    if args.group:
        from armedit import behavior as B
        gdir = B.group_dir(ctx["run"], args.group)
        g = [x for x in B.read_yaml(gdir / "gaps.yaml", []) if x["unit"] != args.unit]
        B.write_yaml(gdir / "gaps.yaml", g + [{"unit": args.unit, "reason": args.reason}])
        if (gdir / "group.yaml").exists():
            workflow._record_cards(gdir, B.load_group(gdir))     # a gap can complete steps 3-5
        return emit(ctx, "gap", {"group": args.group, "unit": args.unit, "reason": args.reason}, args.unit)
    Rulebook(ctx["run"]).add_gap(args.unit, args.reason)
    emit(ctx, "gap", {"unit": args.unit, "reason": args.reason}, args.unit)


def cmd_rulebook(args):
    ctx = context(args)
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
    emit(ctx, "rulebook", out)


def cmd_final_eval(args):
    ctx = context(args)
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
    emit(ctx, "final-eval", {"passed": sum(x["passed"] for x in n), "of": len(n), "rows": rows,
                             "network_test_return": round(r.stats(s)["mean_return"], 1)})


# ---------------------------------------------------------------- edits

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


def cmd_edit_screen(args):
    ctx = context(args)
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
    emit(ctx, "edit-screen", {"request": f"{args.direction} {metric}", "baseline_metric": round(base[metric], 4),
                              "candidates": rows,
                              "next": "combine safe ops and confirm: ae.py edit-check --ops '<json list>' --target ... --save"},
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


def cmd_edit_check(args):
    if args.group:
        return wf(workflow.edit_check, "edit-check")(args)
    if not args.ops or not args.target:
        sys.exit("edit-check needs --group G --name N (step 8), or --ops and --target (whole-network mode)")
    raw_ops = json.loads(Path(args.ops).read_text()) if Path(args.ops).exists() else json.loads(args.ops)
    refuse_unitless_ops(raw_ops)
    ctx = context(args)
    task, rd, T = ctx["task"], ctx["run"], ctx["T"]
    r = runner(ctx)
    t, metric = _target(ctx, args)
    ops = workflow.resolve_ops(task, raw_ops, rd)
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
    emit(ctx, "edit-check", out, args.name)


def cmd_edit_undo(args):
    ctx = context(args)
    d = ctx["run"] / "edits" / args.name
    log = json.loads((d / "edit_log.json").read_text())["ops"]
    restored = edit.undo(load_torch(d / "policy_edited.pt"), log)
    ok = edit.identical(restored, ctx["task"].load_policy())
    if ok:
        save_torch(restored, d / "policy_restored.pt")
    emit(ctx, "edit-undo", {"restored_matches_original": ok, "saved": str(d / "policy_restored.pt") if ok else None}, args.name)


# ---------------------------------------------------------------- behavior-group workflow

def wf(fn, label):
    def cmd(args):
        ctx = context(args)
        target = "-".join(str(x) for x in (getattr(args, "group", None), getattr(args, "member", None),
                                           getattr(args, "cand", None), getattr(args, "name", None)) if x)
        emit(ctx, label, fn(ctx, args), target)
    return cmd


def cmd_final_eval_dispatch(args):
    if getattr(args, "group", None):
        return wf(workflow.group_final_eval, "final-eval")(args)
    return cmd_final_eval(args)


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--task", required=True, help="task adapter .py")
        p.add_argument("--run", help="run directory (default runs/<task NAME>)")
        p.set_defaults(fn=fn)
        return p

    p = add("setup", cmd_setup, "inspect, baseline, state bank, null baselines")
    p.add_argument("--no-bank", action="store_true")
    p.add_argument("--null-units", type=int, default=10)
    p.add_argument("--extra-val-episodes", type=int, default=0,
                   help="record N more episodes' states (seeds SEEDS['val_extra']) into the val bank's extra file, "
                        "for rare units' MCC checks; on an existing bank only this runs")
    p = add("survey", cmd_survey, "switch off every live unit of a layer in rollouts")
    p.add_argument("--layer", help="L1, L2, ... or all (default: last hidden layer)")
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--max-units", type=int, default=400, help="roll out at most this many units (by state score)")
    p = add("profile", cmd_profile, "profile one unit")
    p.add_argument("--unit", required=True)
    p = add("check-rule", cmd_check_rule, "verify a unit rule; --save to write it")
    p.add_argument("--unit", required=True)
    p.add_argument("--fires-when")
    p.add_argument("--matters-when")
    p.add_argument("--tonic", action="store_true")
    p.add_argument("--strength")
    p.add_argument("--meaning", help="your plain-language reading of the rule")
    p.add_argument("--effect-min", type=float, default=0.3, help="list outputs pushed at least this share of the biggest push")
    p.add_argument("--save", action="store_true")
    p.add_argument("--group", help="behavior group: measure the rule on --member's metric and save it to the card")
    p.add_argument("--member", help="member behavior (with --group)")
    p.add_argument("--threshold", type=float, help="firing threshold (default: half the unit's mean positive activation)")
    p.add_argument("--replace", action="store_true", help="with --group --save: overwrite the card's rule even if the earlier one scored better")
    p.add_argument("--force-reason", help="run although the prerequisite checkpoint hasn't passed (logged)")
    p = add("split-jobs", cmd_split_jobs, "jobs for a unit that fires in several situations")
    p.add_argument("--unit", required=True)
    p = add("groups", cmd_groups, "find candidate redundant groups in a layer")
    p.add_argument("--layer")
    p.add_argument("--min-corr", type=float, default=0.8)
    p = add("check-group", cmd_check_group, "verify a group on val rollouts")
    p.add_argument("--layer", required=True)
    p.add_argument("--units", required=True, help="comma-separated unit indices")
    p.add_argument("--meaning")
    p.add_argument("--save", action="store_true")
    p = add("trace", cmd_trace, "drivers of a unit; AND / OR pairs")
    p.add_argument("--unit", required=True)
    p = add("probe", cmd_probe, "is a variable stored in a layer (or the inputs), and used? saves its shift direction")
    p.add_argument("--variable", required=True)
    p.add_argument("--layer", help="input, L1, L2, ... (default: last hidden layer)")
    p.add_argument("--scope", help="fit and test only on states where this condition holds")
    p.add_argument("--keep-fixed", help="comma-separated variables held fixed while the variable moves (partial regression)")
    p.add_argument("--min-r2", type=float, default=0.9,
                   help="shift direction keeps only units that the variable (+ --keep-fixed) determine this tightly")
    p.add_argument("--group", help="with --save: write a direction card into this behavior group")
    p.add_argument("--member", help="with --save: the member behavior the direction is about")
    p.add_argument("--cand", help="with --save: card id, starting with D. (e.g. D.L1.red_x)")
    p.add_argument("--meaning")
    p.add_argument("--save", action="store_true")
    p = add("regimes", cmd_regimes, "operating modes, flown as linear controllers")
    p.add_argument("--layer")
    p.add_argument("--ks", default="2,3,4,6")
    p.add_argument("--save", action="store_true")
    p = add("run", cmd_run, "any intervention spec (JSON or file)")
    p.add_argument("--spec", required=True)
    p.add_argument("--edit", help="edit ops JSON to apply first")
    p.add_argument("--group", help="also measure this behavior group's members and neighbors (group_effects)")
    p.add_argument("--seeds", default="val_rollouts", choices=["screen", "select", "val_rollouts"])
    p.add_argument("--name")
    p = add("gap", cmd_gap, "record an unexplained unit (or, with --group, a member or candidate)")
    p.add_argument("--unit", required=True, help="unit, candidate id, or (with --group) a member name")
    p.add_argument("--group")
    p.add_argument("--reason", required=True)
    p = add("rulebook", cmd_rulebook, "rules, gaps, coverage")
    p.add_argument("--show", action="store_true")
    p = add("final-eval", cmd_final_eval_dispatch, "frozen rules (or a group's cards with --group) on held-out test data")
    p.add_argument("--group")
    p.add_argument("--force-reason")
    p = add("edit-screen", cmd_edit_screen, "candidate edits for a request")
    p.add_argument("--target", required=True, help="action name (discrete) or action dimension name (continuous)")
    p.add_argument("--direction", choices=["decrease", "increase"], default="decrease")
    p.add_argument("--metric", help="episode metric to move (default share_<target> or mean_<target>; or a task METRICS name)")
    p.add_argument("--scales", default="0.8,0.6")
    p = add("edit-check", cmd_edit_check, "confirm an edit; --save to keep it (with --group: step 8 from plan.yaml)")
    p.add_argument("--group", help="step 8: check groups/<group>/edits/<name>/ (request.yaml + plan.yaml)")
    p.add_argument("--force-reason")
    p.add_argument("--ops", help="edit ops JSON or file (whole-network mode)")
    p.add_argument("--target")
    p.add_argument("--direction", choices=["decrease", "increase"], default="decrease")
    p.add_argument("--metric")
    p.add_argument("--goal", type=float, default=0.2, help="required relative change of the metric")
    p.add_argument("--random", type=int, default=10)
    p.add_argument("--name", default="edit")
    p.add_argument("--save", action="store_true")
    p = add("edit-undo", cmd_edit_undo, "restore and verify")
    p.add_argument("--name", required=True)

    def addg(name, fn, help_):
        p = add(name, wf(fn, name), help_)
        p.add_argument("--group", required=True, help="behavior group name (runs/<task>/groups/<name>/)")
        p.add_argument("--force-reason", help="run although the prerequisite checkpoint hasn't passed (logged)")
        return p

    p = addg("group-check", workflow.group_check, "step 1: validate group.yaml")
    p.add_argument("--confirmed-by", choices=["user", "assumed"], help="the user confirmed group.yaml (or 'assumed' if unattended)")
    p = addg("localize", workflow.localize, "step 2: candidates for every member (singles + coupled sets) vs nulls")
    p.add_argument("--layers", help="comma-separated (default: all hidden layers)")
    p.add_argument("--top", type=int, default=10, help="units per member per layer sent to rollouts after the pre-screen")
    p.add_argument("--null", type=int, default=12, help="random units per member per layer for the null")
    p.add_argument("--null-sets", type=int, default=6, help="random sets per size for the set null")
    p.add_argument("--min-corr", type=float, default=0.8, help="correlation for coupled-set clusters")
    p.add_argument("--max-sets", type=int, default=4, help="coupled sets per member per layer")
    p.add_argument("--states", type=int, default=1500, help="in-scope states used by the pre-screen")
    addg("subsets", workflow.subsets, "step 2b: subsets by shared candidates")
    p = addg("set-type", workflow.set_type, "step 3 for a coupled set: OR / AND / additive")
    p.add_argument("--member", required=True)
    p.add_argument("--cand", required=True, help="e.g. L1.n3+n7+n9")
    p.add_argument("--fires-when", help="optional condition for when the set's mean activation is high")
    p.add_argument("--meaning")
    p.add_argument("--save", action="store_true")
    p.add_argument("--replace", action="store_true", help="overwrite the card's rule even if the earlier one scored better")
    p = addg("design-unit", workflow.design_unit, "step 3 for a new unit (add_unit): detector vs the intended condition, no rollouts")
    p.add_argument("--name", required=True, help="the new unit's name (card U.<name>)")
    p.add_argument("--spec", required=True, help="the add_unit op as JSON or a file: layer, detector, action, amount (default amount)")
    p.add_argument("--intended", required=True, help="where the unit should be on, in adapter variables (e.g. 'holding == 1 and grip_x > 0')")
    p.add_argument("--member", help="the member behavior the unit is for (default: the group's only member)")
    p.add_argument("--meaning")
    p.add_argument("--save", action="store_true", help="write cards/U.<name>.yaml (kind new_unit)")
    p = addg("coupling", workflow.coupling, "step 4: what else a candidate touches")
    p.add_argument("--cand", required=True)
    p.add_argument("--null", type=int, default=12)
    p.add_argument("--comp-episodes", type=int, default=5)
    p = addg("sensitivity", workflow.sensitivity, "step 5: dose curve, safe range, efficiency")
    p.add_argument("--cand", required=True)
    p.add_argument("--op", choices=["scale", "bias", "shift", "add_unit", "flip_input"],
                   help="kind of edit (default: scale for units, shift for directions, add_unit for new units, "
                        "flip_input for input cards I.<input>, which it creates for a 0/1 input)")
    p.add_argument("--grid", help="values to try (scale default 1.2,0.9,0.8,0.6,0.4; flip_input default 0,0.25,0.5,0.75,1; "
                                       "bias/shift/add_unit: required)")
    p.add_argument("--gate", help="shift only: a unit/input of the same layer that gates the shift (e.g. a 0/1 input such as holding)")
    p.add_argument("--redefines", help="comma list of outcome names and/or 'return' that the request says change meaning "
                                       "(e.g. wrong_bin,return): the safe range doesn't gate exactly these; list the same "
                                       "names in request.yaml redefines")
    p.add_argument("--outputs", help="comma-separated output names (default: targets of the members it drives)")
    addg("group-rulebook", workflow.group_rulebook, "checkpoint A: assemble and check the group rulebook")
    p = addg("request-check", workflow.request_check, "step 6: validate edits/<name>/request.yaml")
    p.add_argument("--name", required=True)
    p = addg("plan-check", workflow.plan_check, "step 7: validate edits/<name>/plan.yaml")
    p.add_argument("--name", required=True)
    p.add_argument("--approved-by", choices=["user", "assumed"])
    p = addg("edit-accept", workflow.edit_accept, "make a checked edit the new base (stacked edits)")
    p.add_argument("--name", required=True)
    addg("status", workflow.show_status, "where the group is and what to do next")
    p = addg("verdict", workflow.verdict, "close a unit candidate as a failure mode (switching it off only breaks the task)")
    p.add_argument("--cand", required=True, help="the candidate id, e.g. L1.n130")
    p.add_argument("--kind", required=True, choices=["failure_mode"],
                   help="failure_mode: its switch-off moves the member only by breaking the task (success falls); not an edit handle")
    p.add_argument("--reason", required=True, help="the evidence, e.g. 'off in scope: success -0.5, place_dx +3.6 cm'")
    p.add_argument("--member", help="comma-separated members it was a candidate for (default: all it was localized for)")

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
