"""Behavior groups: the unit of understanding in the step-by-step workflow (SKILL.md).

A behavior group is a named set of member behaviors (each a metric + where it happens) plus
neighbors that must stay protected. It lives in <run>/groups/<name>/:

    group.yaml          step 1   (written by the agent; checked by `group-check`)
    candidates.json     step 2   (`localize`)
    subsets.yaml        step 2b  (`subsets`)
    cards/<cand>.yaml   steps 3-5 (`check-rule --group`, `set-type`, `coupling`, `sensitivity`)
    rulebook.yaml       checkpoint A (`group-rulebook`, `final-eval --group`)
    edits/<name>/       steps 6-8 (`request-check`, `plan-check`, `edit-check --group`)
    status.yaml         every checkpoint result, and what to do next (`status`)
    decisions.md        assumptions and forced gates
    gaps.yaml, notes.md

Behavior metric forms (group.yaml `metric`):
    <name>              an adapter METRICS function, applied to the in-scope steps only
                        (fn(actions) or fn(actions, states))
    "step: <formula>"   per-step formula over the adapter variables and a_<action> columns,
                        averaged over in-scope steps, e.g. "step: grip_z" or "step: abs(a_Wrist_Pitch)"
    "first: <formula>"  the formula on the first in-scope step (NaN if the scope never holds)
    "last: <formula>"   the formula on the last in-scope step (NaN if the scope never holds)
    "final: <formula>"  the formula over variables (no actions) on the final observation, the state AFTER
                        the last step: where things ended up (scope ignored)
    return | length     episode return / length (scope ignored)
    "outcome: <o>"      1 if the episode ended with outcome o

The point forms (first / last / final) measure a quantity at one moment, not a share of steps, so
group-check's scope-coverage check skips them.
"""

import inspect
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .conditions import eval_condition, eval_formula, mcc, variable_values

# ---------------------------------------------------------------- metrics (run inside rollouts)


def behavior_specs(group):
    """The behaviors every group rollout measures: members, then neighbors."""
    out = []
    for b in group.get("members", []) + group.get("neighbors", []):
        if "metric" in b:
            out.append({"name": b["name"], "metric": b["metric"], "scope": b.get("scope")})
    return out


def _action_vars(task, actions, discrete):
    a = np.asarray(actions)
    if discrete:
        return {f"a_{n}": (a == i).astype(float) for i, n in enumerate(task.actions)}
    a = np.atleast_2d(a)
    return {f"a_{n}": a[:, i] for i, n in enumerate(task.actions)}


POINT_FORMS = ("first:", "last:", "final:")


def is_point_metric(metric):
    """first: / last: / final: metrics: one moment per episode (no scope-coverage share)."""
    return str(metric).strip().startswith(POINT_FORMS)


def compute_behaviors(task, states, actions, discrete, behaviors, ep_return, length, outcome, final_state=None):
    """Per-episode values for each behavior: beh_<name>, plus the scope share and in-scope share.
    `final_state` is the observation after the last step (for "final:" metrics)."""
    out = {}
    if not behaviors:
        return out
    S = np.asarray(states, dtype=np.float32)
    A = np.asarray(actions)
    vals = variable_values(S, task.variables) if len(S) else {}
    for b in behaviors:
        name, metric, scope = b["name"], str(b["metric"]).strip(), b.get("scope")
        if metric == "return":
            out[f"beh_{name}"] = float(ep_return)
            continue
        if metric == "length":
            out[f"beh_{name}"] = float(length)
            continue
        if metric.startswith("outcome:"):
            out[f"beh_{name}"] = float(outcome == metric.split(":", 1)[1].strip())
            continue
        if metric.startswith("final:"):
            if final_state is None:
                out[f"beh_{name}"] = float("nan")
                continue
            fv = variable_values(np.asarray(final_state, dtype=np.float32)[None], task.variables)
            out[f"beh_{name}"] = float(np.asarray(eval_formula(metric.split(":", 1)[1].strip(), fv)).reshape(-1)[0])
            continue
        m = eval_condition(scope, vals) if scope else np.ones(len(S), bool)
        out[f"beh_{name}__scope_frac"] = float(m.mean()) if len(m) else 0.0
        if metric.startswith(("first:", "last:")):
            idx = np.flatnonzero(m)
            if not len(idx):
                out[f"beh_{name}"] = float("nan")
                continue
            i = int(idx[0] if metric.startswith("first:") else idx[-1])
            v = eval_formula(metric.split(":", 1)[1].strip(), {**vals, **_action_vars(task, A, discrete)})
            out[f"beh_{name}"] = float(np.broadcast_to(np.asarray(v, dtype=float), (len(S),))[i])
            continue
        if metric.startswith("step:"):
            v = eval_formula(metric.split(":", 1)[1].strip(), {**vals, **_action_vars(task, A, discrete)})
            out[f"beh_{name}"] = float(v[m].mean()) if m.any() else float("nan")
            tot = float(np.abs(v).sum())
            out[f"beh_{name}__in_share"] = float(np.abs(v[m]).sum() / tot) if tot > 0 else float("nan")
        elif metric in task.metrics:
            fn = task.metrics[metric]
            two = len(inspect.signature(fn).parameters) >= 2
            call = (lambda a, s: fn(a, s)) if two else (lambda a, s: fn(a))
            if m.any():
                sub = call(A[m], S[m])
                full = call(A, S)
                out[f"beh_{name}"] = float(sub)
                denom = float(full) * len(A)
                out[f"beh_{name}__in_share"] = float(sub) * int(m.sum()) / denom if abs(denom) > 1e-12 else float("nan")
            else:
                out[f"beh_{name}"] = float("nan")
                out[f"beh_{name}__in_share"] = float("nan")
        else:
            raise ValueError(f"unknown metric {metric!r}: use an adapter METRICS name, 'step: <formula>', "
                             f"'first: <formula>', 'last: <formula>', 'final: <formula>', "
                             f"'return', 'length' or 'outcome: <o>'")
    return out


# ---------------------------------------------------------------- group files


def group_dir(run_dir, name):
    d = Path(run_dir) / "groups" / name
    (d / "cards").mkdir(parents=True, exist_ok=True)
    (d / "edits").mkdir(exist_ok=True)
    return d


def load_group(gdir):
    p = gdir / "group.yaml"
    if not p.exists():
        raise FileNotFoundError(f"write {p} first (step 1); see references/behavior-groups.md")
    g = yaml.safe_load(p.read_text())
    for b in g.get("members", []):
        for k in ("name", "metric"):
            if k not in b:
                raise ValueError(f"member {b} needs '{k}'")
    return g


def read_yaml(p, default=None):
    p = Path(p)
    return (yaml.safe_load(p.read_text()) if p.exists() else None) or default


VERSIONED = ("edit_card.yaml", "plan.yaml", "status.yaml")     # files other tools read: stamped with their format
SCHEMA_VERSION = 1


def write_yaml(p, data):
    if Path(p).name in VERSIONED and isinstance(data, dict):
        from . import __version__
        data = {"schema_version": SCHEMA_VERSION, "armedit_version": __version__,
                **{k: v for k, v in data.items() if k not in ("schema_version", "armedit_version")}}
    Path(p).write_text(yaml.safe_dump(_plain(data), sort_keys=False, width=110))


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------------------------------------------------------------- status and gates

STEPS = {
    "1_group": "define the group (group-check)",
    "2_localize": "localize candidates (localize)",
    "2b_subsets": "split into subsets (subsets)",
    "3_mechanism": "mechanism per candidate (check-rule --group / set-type)",
    "4_coupling": "coupling per candidate (coupling)",
    "5_sensitivity": "dose curves per candidate (sensitivity)",
    "A_rulebook": "group rulebook (group-rulebook, then final-eval --group)",
    "6_request": "map the request (request-check)",
    "7_plan": "plan the edit (plan-check)",
    "8_edit": "apply and verify (edit-check --group)",
}


def status(gdir):
    return read_yaml(gdir / "status.yaml", {"checkpoints": {}, "history": []})


def record(gdir, step, passed, checks, nxt, extra=None):
    """Write one checkpoint result to status.yaml. `checks` is {check name: {value, need, ok}}."""
    s = status(gdir)
    entry = {"passed": bool(passed), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": checks,
             "next": nxt, **(extra or {})}
    s["checkpoints"][step] = entry
    s["history"].append({"time": entry["time"], "step": step, "passed": bool(passed),
                         "failed": [k for k, v in checks.items() if isinstance(v, dict) and v.get("ok") is False]})
    s["current"] = step
    s["next"] = nxt
    write_yaml(gdir / "status.yaml", s)
    return entry


def decision(gdir, text):
    with open(gdir / "decisions.md", "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')}: {text}\n")


def gate(gdir, required, force_reason=None):
    """Refuse to run a step whose prerequisite checkpoint hasn't passed, unless forced with a reason
    (which is logged to decisions.md). This keeps the order without making it a fixed pipeline."""
    cp = status(gdir)["checkpoints"]
    missing = [r for r in required if not cp.get(r, {}).get("passed")]
    if not missing:
        return
    if force_reason:
        decision(gdir, f"forced past unpassed checkpoint(s) {missing}: {force_reason}")
        return
    raise SystemExit(json.dumps({"refused": True, "missing_checkpoints": missing,
                                 "what_they_are": {m: STEPS[m] for m in missing},
                                 "how": "pass them first, or re-run with --force-reason '<why>' (logged to decisions.md)"}))


def chk(value, need, ok):
    return {"value": _plain(value), "need": need, "ok": bool(ok)}


def chk_weak(value, need, ok, weak_reason=None):
    """A check whose comparison may be too thin to mean anything. With a `weak_reason` it does not fail
    (ok: true) but is marked weak: report it as weak, never as a pass."""
    if not weak_reason:
        return chk(value, need, ok)
    return {**chk(value, need, True), "weak": True, "weak_reason": weak_reason}


def weak_checks(checks):
    """Names of the checks marked weak."""
    return [k for k, v in checks.items() if isinstance(v, dict) and v.get("weak")]


# ---------------------------------------------------------------- candidates


def cand_id(layer, units):
    units = sorted(int(u) for u in units)
    return f"{layer}.n{units[0]}" if len(units) == 1 else f"{layer}." + "+".join(f"n{u}" for u in units)


def parse_cand(cid):
    layer, rest = cid.split(".", 1)
    return layer, [int(x[1:]) for x in rest.split("+")]


def card_path(gdir, cid):
    return gdir / "cards" / f"{cid}.yaml"


def load_card(gdir, cid):
    return read_yaml(card_path(gdir, cid), None)


def save_card(gdir, cid, section, data, weights, version=None):
    """`weights`: the policy hash the section was measured on; `version`: the run's version id (armedit.versions),
    recorded alongside when known (`status` compares it to find stale cards)."""
    c = load_card(gdir, cid) or {"id": cid}
    c[section] = data
    c.setdefault("weights", {})[section] = weights
    if version:
        c.setdefault("version", {})[section] = version
    write_yaml(card_path(gdir, cid), c)
    return c


def cards(gdir):
    return [yaml.safe_load(p.read_text()) for p in sorted((gdir / "cards").glob("*.yaml"))]


def retire_orphan_cards(gdir, current):
    """Move cards of unit candidates that are no longer in candidates.json to cards/_retired/ (kept, not
    deleted: an earlier localize round's evidence stays readable). Direction cards (from `probe --save`), new-unit
    cards (U.<name>, from `design-unit --save`) and input cards (I.<input>, flip_input) don't come from localize, so
    they are never retired here."""
    out = []
    for p in sorted((gdir / "cards").glob("*.yaml")):
        card = yaml.safe_load(p.read_text()) or {}
        if card.get("kind") in ("direction", "new_unit", "input") or p.stem.startswith(("D.", "U.", "I.")):
            continue
        if p.stem not in current:
            (gdir / "cards" / "_retired").mkdir(exist_ok=True)
            p.replace(gdir / "cards" / "_retired" / p.name)
            out.append(p.stem)
    return out


def attempt_score(res):
    """Rank two checks of the same rule: passed first, then fewer failed checks, then higher MCC /
    recovery / true-share margin."""
    a = res.get("activation", {}).get("mcc") or 0
    rec = res.get("replacement", {}).get("recovery") or 0
    cond = res.get("condition", {})
    margin = (cond.get("true_share") or 0) - (cond.get("false_share") or 0)
    return (bool(res.get("passed")), -len(res.get("failed", [])), a + rec + margin)


def keep_best(old, new, replace=False):
    """Save a new rule attempt without losing a better earlier one. Every attempt goes to `attempts`."""
    hist = list((old or {}).get("attempts", []))
    if old and "checks" in old:
        hist.append({k: old.get(k) for k in ("fires_when", "matters_when", "strength", "type", "verified")} |
                    {"failed": old["checks"].get("failed")})
    hist = [h for i, h in enumerate(hist) if h not in hist[:i]]
    if old and "checks" in old and not replace and attempt_score(old["checks"]) > attempt_score(new["checks"]):
        kept = dict(old)
        hist = hist[:-1]          # the kept rule is the current one, not a past attempt
        kept["attempts"] = hist + [{k: new.get(k) for k in ("fires_when", "matters_when", "strength", "type", "verified")}
                                   | {"failed": new["checks"].get("failed")}]
        return kept, False
    new = dict(new)
    new["attempts"] = hist
    return new, True


# ---------------------------------------------------------------- numbers


ABSOLUTE = set()      # behaviors measured as absolute change (group.yaml `change: absolute`); set by open_group


def rel(new, base, absolute=False):
    if new is None or base is None or not np.isfinite(new) or not np.isfinite(base):
        return float("nan")
    if absolute:
        return new - base
    return (new - base) / abs(base) if abs(base) > 1e-9 else new - base


def effects(base, new, names):
    """Change of each behavior: relative ((new - base) / |base|) by default, absolute (new - base, in the
    metric's own units) for behaviors declared `change: absolute` in group.yaml."""
    out = {n: rel(new.get(f"beh_{n}"), base.get(f"beh_{n}"), n in ABSOLUTE) for n in names}
    out["return_frac"] = new["mean_return"] / base["mean_return"] if base["mean_return"] else float("nan")
    return out


def paired_p_metric(base_eps, new_eps, name):
    from scipy.stats import ttest_rel
    b = np.array([e.get(f"beh_{name}", np.nan) for e in base_eps], float)
    n = np.array([e.get(f"beh_{name}", np.nan) for e in new_eps], float)
    ok = np.isfinite(b) & np.isfinite(n)
    if ok.sum() < 3 or np.allclose(b[ok], n[ok]):
        return 1.0
    return float(ttest_rel(b[ok], n[ok]).pvalue)


def scope_mask(obs, variables, scope):
    return eval_condition(scope, variable_values(obs, variables)) if scope else np.ones(len(obs), bool)


def zero_spec(layer, units, scope=None):
    op = {"layer": layer, "op": "zero", "units": [int(u) for u in units]}
    if scope:
        op["when"] = scope
    return [op]


def bad_outcomes(stats):
    return [k for k in stats if k.startswith("outcome_") and k not in ("outcome_rest", "outcome_success")]


def outcome_changes(base, new):
    """Bad-outcome rates before and after, and the change (the limit applies to the change)."""
    keys = sorted(set(bad_outcomes(base)) | set(bad_outcomes(new)))
    return {k[8:]: {"original": base.get(k, 0.0), "edited": new.get(k, 0.0), "change": new.get(k, 0.0) - base.get(k, 0.0)}
            for k in keys}


def outcome_names(stats):
    """Outcome names present in a stats dict (outcome_<name> keys)."""
    return {k[len("outcome_"):] for k in stats if k.startswith("outcome_")}


def redefined_values(base, new, redefines):
    """What the redefined names did (information only): {name: {original, edited, change}}; "return" also gives
    return_frac."""
    out = {}
    for n in redefines or []:
        if n == "return":
            b, e = float(base.get("mean_return", 0.0)), float(new.get("mean_return", 0.0))
            out[n] = {"original": b, "edited": e, "change": e - b, "return_frac": e / b if b else float("nan")}
        else:
            b, e = float(base.get(f"outcome_{n}", 0.0)), float(new.get(f"outcome_{n}", 0.0))
            out[n] = {"original": b, "edited": e, "change": e - b}
    return out


def safe(new, base, T, neighbor_effects=None, neighbor_tol=None, redefines=None, neighbor_sides=None):
    """Return ≥ floor, bad outcome rates rise ≤ limit, neighbors within tolerance. `redefines` (request.yaml): outcome
    names, and/or "return", that the request itself says change meaning: exactly those are not gated.
    `neighbor_sides` ({name: "no_decrease" | "no_increase"}): a neighbor that is good when higher (return, success)
    is unsafe only when it drops by more than its tolerance, a bad outcome only when it rises; others both ways."""
    redef = set(redefines or [])
    skip = {f"outcome_{n}" for n in redef}
    keys = (set(bad_outcomes(base)) | set(bad_outcomes(new))) - skip
    rise = max([new.get(k, 0) - base.get(k, 0) for k in keys], default=0)
    ret_ok = "return" in redef or new["mean_return"] >= T["edit_return_frac"] * base["mean_return"]
    ok = ret_ok and rise <= T["edit_max_outcome_rise"]
    if neighbor_effects and neighbor_tol:
        sides = neighbor_sides or {}
        for n, e in neighbor_effects.items():
            if not np.isfinite(e):
                continue
            side = sides.get(n)
            moved = -e if side == "no_decrease" else e if side == "no_increase" else abs(e)
            if moved > neighbor_tol.get(n, np.inf):
                ok = False
    return bool(ok)


def mcc_of(cond, obs, variables, fires):
    return mcc(eval_condition(cond, variable_values(obs, variables)), fires)
