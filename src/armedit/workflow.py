"""The step-by-step behavior-group workflow (SKILL.md). One function per step; each computes its
checkpoint, writes it to the group's status.yaml, and returns a compact result for the CLI to print.

Steps and commands:
    1   group-check      validate group.yaml (metrics stable, scopes cover, members related, size)
    2   localize         candidates for every member at once: singles + coupled sets, against nulls
    2b  subsets          split members into subsets by shared candidates; card skeletons
    3   check-rule --group / set-type    mechanism, measured on the member's metric
    4   coupling         inside / outside / unit-to-unit (compensation)
    5   sensitivity      dose curves, safe range, efficiency
    A   group-rulebook, final-eval --group
    6   request-check    7  plan-check    8  edit-check --group    edit-accept (appends a layer: armedit.versions)
"""

import copy
import json
from pathlib import Path

import numpy as np

from . import analysis, bank, edit, versions
from . import behavior as B
from .analysis import forward, live_units, readout_push
from .conditions import variable_values
from .rollouts import Runner
from .structure import correlated_clusters
from .task import policy_hash  # noqa: F401  (also used as workflow.policy_hash by ops/inspect.py)


# ---------------------------------------------------------------- shared

def open_group(ctx, name, need=None, force=None):
    gdir = B.group_dir(ctx["run"], name)
    g = B.load_group(gdir)
    B.ABSOLUTE = {b["name"] for b in g.get("members", []) + g.get("neighbors", []) if b.get("change") == "absolute"}
    if need:
        if {"2_localize", "2b_subsets"} & set(need):
            mark_unit_free(gdir)
        B.gate(gdir, need, force)
    if "runner" not in ctx:
        ctx["runner"] = Runner(ctx["task"], ctx["run"], behaviors=B.behavior_specs(g))
    return gdir, g, ctx["runner"]


UNIT_FREE_REASON = ("no candidates.json: this group is made only of new-unit (add_unit), direction and/or input "
                    "(flip_input) cards, so there is nothing to localize or split into subsets")


def mark_unit_free(gdir):
    """A group with no localize result (no candidates.json) whose cards are new units (design-unit), directions
    (probe --save) and/or 0/1 inputs (I.<input>, flip_input): steps 2 and 2b don't apply. Once step 1 has passed, record them in status.yaml as
    `not_applicable` (passed: true, with the reason): not a forced gate. Returns the steps marked."""
    if (gdir / "candidates.json").exists():
        return []
    st = B.status(gdir)
    cp = st.setdefault("checkpoints", {})
    if not (cp.get("1_group") or {}).get("passed"):
        return []
    if not any(_is_direction(c) or _is_new_unit(c) or _is_input(c) for c in B.cards(gdir)):
        return []
    import time
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    marked = []
    for step in ("2_localize", "2b_subsets"):
        if (cp.get(step) or {}).get("passed"):
            continue
        cp[step] = {"passed": True, "not_applicable": True, "time": now, "checks": {}, "reason": UNIT_FREE_REASON,
                    "next": "steps 3-5 on the new-unit / direction cards"}
        st.setdefault("history", []).append({"time": now, "step": step, "passed": True, "not_applicable": True,
                                             "failed": []})
        marked.append(step)
    if marked:
        B.write_yaml(gdir / "status.yaml", st)
    return marked


def seeds(ctx, name):
    return list(ctx["task"].seeds[name])


def names(g):
    return [b["name"] for b in B.behavior_specs(g)]


def member(g, name):
    for m in g["members"]:
        if m["name"] == name:
            return m
    raise SystemExit(f"no member {name!r} in group {g['name']}; members: {[m['name'] for m in g['members']]}")


def targets_idx(task, m):
    return [task.actions.index(t) for t in m.get("targets", task.actions)]


def cand_json(gdir):
    p = gdir / "candidates.json"
    if not p.exists():
        raise SystemExit("run `localize` first (step 2)")
    return json.loads(p.read_text())


def scoped_null(cj, mname, layer, size=1):
    key = f"{mname}|{layer}|{size}"
    return cj["nulls"].get(key, cj["nulls"].get(f"{mname}|{layer}|1", 0.0))


def behavior_entry(g, name):
    """The group.yaml entry (member or neighbor) called `name`, or None."""
    for b in g.get("members", []) + g.get("neighbors", []):
        if b.get("name") == name:
            return b
    return None


def min_effect(T, b, g):
    """(value, source): the smallest change of behavior `b` that counts (localize's beats-null minimum,
    sensitivity's usable threshold for direction / new-unit cards). An explicit `min_effect` in group.yaml wins.
    A `change: absolute` behavior is measured in its own units (e.g. metres), so the relative default
    localize_min_effect would be read in the wrong units: its default is absolute_min_effect_frac x its goal size
    (its own goal_size, else the group's). Relative behaviors: localize_min_effect."""
    b = b or {}
    if b.get("min_effect") is not None:
        return float(b["min_effect"]), "min_effect in group.yaml"
    if b.get("change") == "absolute":
        goal = float(b.get("goal_size", g.get("goal_size", 0.2)))
        frac = float(T.get("absolute_min_effect_frac", 0.25))
        return frac * goal, f"absolute_min_effect_frac {frac} x goal_size {goal}"
    return float(T["localize_min_effect"]), "localize_min_effect (relative)"


def keep_tol(g, T, name):
    """(value, source): how far a kept behavior (neighbor, or a member in a request's `keep`) may move.
    An explicit `tolerance` wins. A `change: absolute` behavior without one gets its own min_effect (neighbor_tol
    0.1 would be 10 cm for a position in metres); outcome rates ("outcome: ...") are shares of episodes, not
    readings in a goal's units, so they keep neighbor_tol. Everything else: neighbor_tol."""
    b = behavior_entry(g, name)
    dflt = float(T.get("neighbor_tol", 0.1))
    if b is None:
        return dflt, "neighbor_tol"
    if b.get("tolerance") is not None:
        return float(b["tolerance"]), "tolerance in group.yaml"
    if b.get("change") == "absolute" and not str(b.get("metric", "")).strip().startswith("outcome:"):
        v, src = min_effect(T, b, g)
        return v, f"its min_effect ({src})"
    return dflt, "neighbor_tol"


def neighbor_tol(g, T, everywhere_null=None):
    tol = {}
    for nb in g.get("neighbors", []):
        if "metric" in nb:
            tol[nb["name"]] = keep_tol(g, T, nb["name"])[0]
    return tol


GOOD_OUTCOMES = ("success",)      # outcomes that are good when higher (like the return); other outcomes are bad


def neighbor_sides(g):
    """{neighbor: side} for dose-curve safety: a neighbor measuring the return or a good outcome ("outcome: success")
    is unsafe only when it drops ("no_decrease"), a bad outcome ("outcome: wrong_bin") only when it rises
    ("no_increase"). Other neighbors are not listed: they count both ways."""
    out = {}
    for nb in g.get("neighbors", []):
        m = str(nb.get("metric", "")).strip()
        if m == "return":
            out[nb["name"]] = "no_decrease"
        elif m.startswith("outcome:"):
            o = m.split(":", 1)[1].strip()
            if o in GOOD_OUTCOMES:
                out[nb["name"]] = "no_decrease"
            elif o != "rest":
                out[nb["name"]] = "no_increase"
    return out


def ops_for(pol, task, layer, units, outputs, scale):
    """Edit ops that move a candidate's push: readout weights onto the target outputs for a last
    hidden layer unit, all outgoing weights otherwise."""
    if layer == pol.hidden_names[-1]:
        return [{"op": "scale_out", "layer": layer, "unit": int(u), "output": int(o), "scale": float(scale)}
                for u in units for o in outputs]
    return [{"op": "scale_unit", "layer": layer, "unit": int(u), "scale": float(scale)} for u in units]


def _unit_index(task, layer, key):
    """'n12' / 12 / '12' -> 12; on the input layer also an INPUTS name ('holding')."""
    if isinstance(key, (int, np.integer)):
        return int(key)
    key = str(key)
    if key.lstrip("-").isdigit():
        return int(key)
    if key.startswith("n") and key[1:].isdigit():
        return int(key[1:])
    if layer == "input" and key in task.inputs:
        return task.inputs.index(key)
    raise SystemExit(f"unknown unit {key!r} on layer {layer}" +
                     (f"; inputs: {task.inputs}" if layer == "input" else ""))


def _gate_norm_value(g):
    try:
        g = float(g)
    except (TypeError, ValueError):
        raise SystemExit(f"gate_norm must be a positive number, got {g!r}")
    if not g > 0:
        raise SystemExit(f"gate_norm must be a positive number, got {g!r}")
    return g


def _below_name(layer):
    """The layer an add_unit detector reads: the raw input for L1, L(n-1) for Ln."""
    if not (isinstance(layer, str) and layer.startswith("L") and layer[1:].isdigit() and int(layer[1:]) >= 1):
        raise SystemExit(f"add_unit layer must be a hidden layer (L1, L2, ...), got {layer!r}")
    i = int(layer[1:])
    return "input" if i == 1 else f"L{i - 1}"


def _ukey(task, layer, key):
    """A unit key of `layer` as a plain string: an index, or "U.<name>" (an added unit) kept as is."""
    if isinstance(key, str) and key.startswith("U."):
        return key
    return str(_unit_index(task, layer, key))


def _file_vector(path, layer, what, base=None):
    spec = json.loads(edit.at_base(path, base).read_text())
    if isinstance(spec, dict) and spec.get("layer") not in (None, layer):
        raise SystemExit(f"the {what} in {path} is a direction of layer {spec['layer']!r}, but the new unit is in "
                         f"{layer}: a shift action moves a direction of the new unit's OWN layer. "
                         + ("An input-layer direction can't be gated by a hidden unit; " if spec["layer"] == "input" else "")
                         + f"probe the quantity at {layer} (`probe --layer {layer} --variable V --save`) and use that "
                           f"direction file")
    return [float(x) for x in (spec["vector"] if isinstance(spec, dict) else spec)]


def resolve_add_unit(task, o, base=None):
    """An add_unit op with names turned into indices: detector terms and gate (INPUTS names for L1, "nK" for
    hidden layers, "U.<name>" kept), push outputs (ACTIONS names), shift vector ({"file"} inlined, so results
    cache by content; {"nK": coef} keys)."""
    o = json.loads(json.dumps(o))
    L = o.get("layer")
    below = _below_name(L)
    if not o.get("name"):
        raise SystemExit("add_unit needs a \"name\"")
    det = dict(o.get("detector") or {})
    det["terms"] = {_ukey(task, below, k): float(w) for k, w in (det.get("terms") or {}).items()}
    if det.get("gate") is not None:
        det["gate"] = _ukey(task, below, det["gate"])
    o["detector"] = det
    act = dict(o.get("action") or {})
    if len([k for k in ("push", "shift") if k in act]) != 1:
        raise SystemExit("add_unit needs exactly one action: {\"push\": {output: coef}} or {\"shift\": {\"vector\": ...}}")
    if "push" in act:
        push = {}
        for k, c in act["push"].items():
            if isinstance(k, str) and not k.lstrip("-").isdigit():
                if k not in task.actions:
                    raise SystemExit(f"push output {k!r} is not an action; actions: {task.actions}")
                k = task.actions.index(k)
            push[str(int(k))] = float(c)
        act["push"] = push
    else:
        sh = act["shift"]
        sh = dict(sh) if isinstance(sh, dict) and "vector" in sh else {"vector": sh}
        v = sh["vector"]
        if isinstance(v, dict) and "file" in v:
            v = _file_vector(v["file"], L, "shift vector", base)
        elif isinstance(v, dict):
            v = {_ukey(task, L, k): float(c) for k, c in v.items()}
        else:
            v = [float(x) for x in v]
        sh["vector"] = v
        act["shift"] = sh
    o["action"] = act
    o["amount"] = float(o.get("amount", 1.0))
    return o


_BINARY_CACHE = {}


def binary_inputs(task, run=None):
    """Indices of the raw inputs whose every value in the state bank (train + val) is exactly 0 or 1. `run` is the
    run directory (default runs/<task name> under the current directory, the compatibility default without a
    workspace)."""
    rd = Path(run) if run is not None else Path.cwd() / "runs" / task.name
    files = [f for f in (rd / "bank" / "train.npz", rd / "bank" / "val.npz") if f.exists()]
    if not files:
        raise SystemExit(f"flip_input needs the state bank to check that the input is 0/1: no {rd / 'bank'} "
                         f"(run `armedit setup --task ...` first)")
    key = tuple((str(f.resolve()), f.stat().st_mtime_ns) for f in files)
    if key not in _BINARY_CACHE:
        obs = np.concatenate([np.load(f)["obs"] for f in files])
        _BINARY_CACHE[key] = [i for i in range(obs.shape[1]) if np.isin(obs[:, i], (0.0, 1.0)).all()]
    return list(_BINARY_CACHE[key])


def _input_name(task, i):
    return task.inputs[i] if i < len(task.inputs) else f"n{i}"


def resolve_flip_input(task, o, run=None):
    """A flip_input op with its input as an index (INPUTS name, "nK" or index), checked to be 0/1 in the state bank,
    and its amount checked to lie in [0, 1]. Adds "layer": "input" (what it edits: how the first layer reads it)."""
    o = dict(o)
    if o.get("input") is None:
        raise SystemExit("flip_input needs \"input\": an INPUTS name or index of a 0/1 input")
    i = _unit_index(task, "input", o["input"])
    binary = binary_inputs(task, run)
    if i not in binary:
        raise SystemExit(f"flip_input input {o['input']!r} is not a 0/1 input (its state-bank values are not all 0 "
                         f"or 1); the binary inputs are: {[_input_name(task, j) for j in binary]}")
    try:
        a = float(o.get("amount", 1.0))
    except (TypeError, ValueError):
        raise SystemExit(f"flip_input amount must be a number in [0, 1], got {o.get('amount')!r}")
    if not 0.0 <= a <= 1.0:
        raise SystemExit(f"flip_input amount must lie in [0, 1] (0 = no change, 1 = the input read as 1 - x), got {a}")
    o.update(input=i, amount=a, layer="input")
    return o


def input_card(task, cid, run=None):
    """The card of a 0/1 input, I.<input>: what flip_input edits. No localize needed: the first layer reads it."""
    if not str(cid).startswith("I."):
        raise SystemExit(f"an input card id is I.<input>, got {cid!r}")
    i = resolve_flip_input(task, {"op": "flip_input", "input": cid[2:], "amount": 0.0}, run)["input"]
    return {"id": f"I.{_input_name(task, i)}", "kind": "input", "layer": "input", "input": _input_name(task, i),
            "input_index": i}


def resolve_ops(task, ops, run=None, base=None):
    """Edit ops may name outputs ("Jaw"), inputs ("holding") and units ("n12"), or index them.
    Unknown names fail here, with the list. `run`: the run directory (flip_input checks the input in its state bank).
    `base`: the folder relative `file` paths are read from (the workspace root; None: the current folder)."""
    out = []
    for o in ops or []:
        o = dict(o)
        if o.get("op") == "add_unit":
            out.append(resolve_add_unit(task, o, base))
            continue
        if o.get("op") == "flip_input":
            out.append(resolve_flip_input(task, o, run))
            continue
        if "output" in o and isinstance(o["output"], str):
            if o["output"] not in task.actions:
                raise SystemExit(f"edit op output {o['output']!r} is not an action; actions: {task.actions}")
            o["output"] = task.actions.index(o["output"])
        if o.get("op") in ("shift", "bias"):
            if isinstance(o.get("vector"), dict) and "file" in o["vector"]:
                # inline the file's numbers: results are cached by the op's content, not by a file name
                spec = json.loads(edit.at_base(o["vector"]["file"], base).read_text())
                o["vector"] = [float(x) for x in (spec["vector"] if isinstance(spec, dict) else spec)]
            if o.get("gate") is not None:
                o["gate"] = _gate_key(task, o["layer"], o["gate"])
            if o.get("gate_norm") is not None:
                o["gate_norm"] = _gate_norm_value(o["gate_norm"])
            if isinstance(o.get("vector"), dict) and "file" not in o["vector"]:
                o["vector"] = {str(_unit_index(task, o["layer"], k)): v for k, v in o["vector"].items()}
            if "unit" in o:
                o["unit"] = _unit_index(task, o["layer"], o["unit"])
        out.append(o)
    return out


def _gate_key(task, layer, key):
    """A shift gate: an index (from "nK", an index or an INPUTS name), or "U.<name>" kept as is: a unit added by an
    add_unit op earlier in the same op list (edits resolve it when they are applied; `run` specs with
    resolve_unit_gates)."""
    if isinstance(key, str) and key.startswith("U."):
        return key
    return _unit_index(task, layer, key)


def resolve_unit_gates(policy, spec, edit_ops):
    """`run` interventions gated by an added unit ("gate": "U.<name>"): the unit is added by an add_unit op among the
    edit ops (moved there from the spec, or given with --edit). Resolve the gate to [[index, sign], ...] of the edited
    network (a step unit is its two halves, +1 and -1: their signed sum is its activity s) and pad the op's vector
    with zeros over the appended units, so the intervention reads the same activity the edited network computes."""
    if not any(isinstance(o.get("gate"), str) and o["gate"].startswith("U.") for o in spec or []):
        return spec
    edited = edit.apply(policy, edit_ops)[0] if edit_ops else policy
    out = []
    for o in spec:
        o = dict(o)
        if isinstance(o.get("gate"), str) and o["gate"].startswith("U."):
            try:
                o["gate"] = [[int(i), float(sg)] for i, sg in edit.ref(edited, o["layer"], o["gate"])]
            except ValueError as ex:
                raise SystemExit(f"gate {o['gate']}: {ex} (an add_unit op that adds it must come with the run: in "
                                 f"--spec or --edit)")
            if "vector" in o:
                o["vector"] = edit.dense_vector(edited, o).tolist()
        out.append(o)
    return out


def resolve_spec(task, policy, spec, base=None):
    """Intervention specs for `run`: the same vector forms as edit ops ({"file": ...}, {"name or nK": coef},
    a list), named gates and named units, turned into plain numbers (also so results cache by content)."""
    out = []
    for o in spec or []:
        o = dict(o)
        if o.get("op") == "add_unit":
            # an edit, not an activity intervention: `run` moves it to the edit ops (names resolved the same way)
            out.append(resolve_add_unit(task, o, base))
            continue
        if o.get("op") == "flip_input":
            raise SystemExit("flip_input is a weight edit: pass it with `run --edit`, not in --spec")
        L = o.get("layer")
        if isinstance(o.get("vector"), dict):
            n = policy.layers[edit._k_reading(policy, L)].in_features
            o["vector"] = edit.dense_vector(policy, {**o, "vector": o["vector"]}, base).tolist() if "file" in o["vector"] else \
                edit.dense_vector(policy, {**o, "vector": {str(_unit_index(task, L, k)): v for k, v in o["vector"].items()}}).tolist()
            assert len(o["vector"]) == n
        if o.get("gate") is not None:
            o["gate"] = _gate_key(task, L, o["gate"])
        if o.get("gate_norm") is not None:
            o["gate_norm"] = _gate_norm_value(o["gate_norm"])
        if "units" in o:
            o["units"] = [_unit_index(task, L, u) for u in o["units"]]
        out.append(o)
    return out


def card_targets(task, g, card):
    """Output indices a candidate's edits should act on: targets of the members it drives."""
    drives = (card.get("coupling") or {}).get("drives") or list((card.get("localize") or {}).keys()) or \
        [m["name"] for m in g["members"]]
    idx = set()
    for mn in drives:
        try:
            idx |= set(targets_idx(task, member(g, mn)))
        except SystemExit:
            pass
    return sorted(idx) or list(range(len(task.actions)))


def beats_null(effect, null_p90, margin, min_effect):
    """Step 2: a candidate counts only if |effect| > margin x the null's 90th percentile and >= min_effect."""
    return bool(np.isfinite(effect) and abs(effect) > margin * null_p90 and abs(effect) >= min_effect)


def goal_met(change, direction, size, tol):
    """Step 8: the change reaches >= (1 - tol) x the requested size in the requested direction."""
    sign = -1 if direction == "decrease" else 1
    return bool(np.isfinite(change) and sign * change >= (1 - tol) * size)


def beats_random_check(edit_change, best_safe, n_safe, min_safe, n_random=None, extra_value=None, extra_weak=None):
    """Step 8 `beats_random`: the edit's change (signed toward the request) beats every safe random edit of the same
    shape. Fewer than `min_safe` safe random edits make the check weak, never a pass: it still fails when a safe
    random edit beat the edit; with no safe random edit at all it stays weak-ok."""
    n_random = n_safe if n_random is None else n_random
    few = None if n_safe >= min_safe else (f"only {n_safe} of {n_random} random edits were safe (< min_safe_random "
                                           f"{min_safe}): too few to compare with")
    weak = "; ".join(x for x in (few, extra_weak) if x) or None
    c = B.chk({"edit": edit_change, "best_safe_random": best_safe, "safe_random": n_safe, "random_edits": n_random,
               **(extra_value or {})},
              f"beats every safe random edit of the same shape (>= {min_safe} safe random edits to compare with)",
              best_safe is None or edit_change > best_safe)
    return {**c, "weak": True, "weak_reason": weak} if weak else c


def undo_exact_check(restored):
    """Step 8 `undo_exact`: the value is the result (undo restores the weights bit for bit)."""
    return B.chk(bool(restored), "undo restores the weights bit for bit", restored)


def additivity(combined, summed, direction, tol):
    """Step 7: (ok, record_combined, shortfall). Fails only when the combined edit falls short of the sum of
    singles (in the requested direction) by more than tol of |sum|, or has the opposite sign. Overshooting in
    the requested direction passes. The combined value becomes the corrected prediction when it is off the sum
    by more than tol either way."""
    sign = -1 if direction == "decrease" else 1
    if not (np.isfinite(combined) and np.isfinite(summed)) or abs(summed) <= 1e-9:
        return False, True, float("inf")
    shortfall = sign * (summed - combined) / abs(summed)        # > 0: short of the sum in the requested direction
    opposite = combined * summed < 0
    ok = not opposite and shortfall <= tol
    return bool(ok), bool(abs(combined - summed) / abs(summed) > tol), float(shortfall)


# ---------------------------------------------------------------- step 1

def group_check(ctx, args):
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group)
    s = seeds(ctx, "val_rollouts")
    eps = r.episodes(s)
    train = bank.load(ctx["run"], "train")["obs"]
    goal = float(g.get("goal_size", 0.2))
    checks, per = {}, {}
    masks = {}
    for m in g["members"]:
        v = np.array([e.get(f"beh_{m['name']}", np.nan) for e in eps], float)
        v = v[np.isfinite(v)]
        mean = float(v.mean()) if len(v) else float("nan")
        se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
        rel_se = se / abs(mean) if mean and np.isfinite(mean) else float("nan")
        point = B.is_point_metric(m["metric"])
        cov = None if point else (np.nanmean([e.get(f"beh_{m['name']}__in_share", np.nan) for e in eps])
                                  if m.get("scope") else 1.0)
        masks[m["name"]] = B.scope_mask(train, task.variables, m.get("scope"))
        per[m["name"]] = {"mean": mean, "se": se, "episodes_with_value": int(len(v)),
                          "scope_share_of_states": float(masks[m["name"]].mean()), "metric_share_in_scope": cov}
        if m.get("change") == "absolute":
            # a reading (e.g. a position at the in-scope moments): noise in the metric's own units vs the goal size
            # in those units; scope coverage doesn't apply (the quantity exists at every step)
            g_abs = float(m.get("goal_size", goal))
            checks[f"stable:{m['name']}"] = B.chk(se, f"<= {T['metric_stability']} x goal {g_abs} (absolute)",
                                                 np.isfinite(se) and se <= T["metric_stability"] * g_abs)
        else:
            checks[f"stable:{m['name']}"] = B.chk(rel_se, f"<= {T['metric_stability']} x goal {goal}",
                                                 np.isfinite(rel_se) and rel_se <= T["metric_stability"] * goal)
            if not point:       # first: / last: / final: read one moment; there is no share of steps to cover
                checks[f"covers:{m['name']}"] = B.chk(cov, f">= {T['scope_coverage']}",
                                                     np.isfinite(cov) and cov >= T["scope_coverage"])
    ms = g["members"]
    if len(ms) > 1:
        for m in ms:
            best = 0.0
            for o in ms:
                if o is m:
                    continue
                a, b = masks[m["name"]], masks[o["name"]]
                ov = (a & b).sum() / max(min(a.sum(), b.sum()), 1)
                shared = bool(set(m.get("targets", task.actions)) & set(o.get("targets", task.actions)))
                best = max(best, ov if not shared else max(ov, 1.0))
            checks[f"related:{m['name']}"] = B.chk(best, f">= {T['member_overlap']} state overlap or a shared target",
                                                  best >= T["member_overlap"])
    union = np.zeros(len(train), bool)
    for a in masks.values():
        union |= a
    # information only: size is judged by members here and by candidates in step 2
    info = {"scope_union_share_of_states": round(float(union.mean()), 4),
            "note": "share of train states inside any member's scope; information only (not a gate)"}
    checks["size:members"] = B.chk(len(ms), f"<= {T['group_max_members']}", len(ms) <= T["group_max_members"])
    for nb in g.get("neighbors", []):
        if "metric" in nb:
            v = [e.get(f"beh_{nb['name']}", np.nan) for e in eps]
            per[nb["name"]] = {"mean": float(np.nanmean(v)), "neighbor": True}
    machine_ok = all(c["ok"] for c in checks.values())
    if args.confirmed_by:
        if args.confirmed_by == "assumed":
            B.decision(gdir, f"group.yaml not confirmed by the user (unattended run); assumed as written")
        checks["user_confirmed"] = B.chk(args.confirmed_by, "user or assumed", True)
    else:
        checks["user_confirmed"] = B.chk(None, "show group.yaml to the user, then re-run with --confirmed-by user", False)
    passed = machine_ok and bool(args.confirmed_by)
    fails = [k for k, c in checks.items() if not c["ok"]]
    nxt = ("localize --group " + g["name"]) if passed else _step1_hint(fails)
    B.record(gdir, "1_group", passed, checks, nxt, {"values": per, "info": info})
    return {"group": g["name"], "passed": passed, "failed": fails, "values": per, "checks": checks, "info": info,
            "next": nxt}


def _step1_hint(fails):
    h = []
    if any(f.startswith("stable") for f in fails):
        h.append("noisy metric: more seeds (SEEDS in the adapter), a smoother metric, or a bigger goal_size")
    if any(f.startswith("covers") for f in fails):
        h.append("scope misses where the behavior happens: widen it or add an adapter variable")
    if any(f.startswith("related") for f in fails):
        h.append("unrelated members: split into separate groups")
    if any(f.startswith("size") for f in fails):
        h.append("group too large: split by phase x output")
    if "user_confirmed" in fails:
        h.append("show group.yaml to the user; re-run with --confirmed-by user (or 'assumed' if unattended)")
    return "; ".join(h)


# ---------------------------------------------------------------- step 2

def _prescreen(pol, obs, layer, units, tidx, discrete):
    raw0, _, a0 = forward(pol, obs)
    out = {}
    for j in units:
        raw1, _, a1 = forward(pol, obs, B.zero_spec(layer, [j]))
        if discrete:
            d = raw1 - raw0
            out[int(j)] = float(np.abs(d[:, tidx] - d.mean(1, keepdims=True)).mean())
        else:
            out[int(j)] = float(np.abs(a1[:, tidx] - a0[:, tidx]).mean())
    return out


def localize(ctx, args):
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, ["1_group"], args.force_reason)
    pol = r.base
    rng = np.random.default_rng(0)
    train = bank.load(ctx["run"], "train")["obs"]
    _, acts, _ = forward(pol, train)
    layers = args.layers.split(",") if args.layers else pol.hidden_names
    live = {L: live_units(acts, L) for L in layers}
    s = seeds(ctx, "screen")
    base = r.stats(s)
    nm = names(g)
    jobs = {}       # spec key -> spec

    def add(spec):
        k = json.dumps(spec, sort_keys=True)
        jobs[k] = spec
        return k

    plan = []       # (kind, member, layer, units, key, extra)
    for m in g["members"]:
        sc_mask = B.scope_mask(train, task.variables, m.get("scope"))
        sub = train[sc_mask]
        if len(sub) > args.states:
            sub = sub[rng.choice(len(sub), args.states, replace=False)]
        tidx = targets_idx(task, m)
        for L in layers:
            pre = _prescreen(pol, sub, L, live[L], tidx, pol.discrete)
            top = sorted(pre, key=lambda j: -pre[j])[:args.top]
            for j in top:
                plan.append(("single", m["name"], L, (j,), add(B.zero_spec(L, [j], m.get("scope"))), pre[j]))
            for j in rng.choice(live[L], min(args.null, len(live[L])), replace=False):
                plan.append(("null", m["name"], L, (int(j),), add(B.zero_spec(L, [j], m.get("scope"))), None))
            plan.append(("layer", m["name"], L, tuple(int(x) for x in live[L]),
                         add(B.zero_spec(L, live[L], m.get("scope"))), None))
            clusters = [c for c in correlated_clusters(pol, train, L, args.min_corr) if set(c["members"]) & set(top)]
            clusters = sorted(clusters, key=lambda c: -sum(pre.get(u, 0) for u in c["members"]))[:args.max_sets]
            sizes = set()
            for c in clusters:
                us = tuple(c["members"])
                sizes.add(len(us))
                plan.append(("set", m["name"], L, us, add(B.zero_spec(L, us, m.get("scope"))), c["mean_corr"]))
                for u in us:
                    plan.append(("setmember", m["name"], L, (u,), add(B.zero_spec(L, [u], m.get("scope"))), None))
            for k in sizes:
                for _ in range(args.null_sets):
                    us = tuple(int(x) for x in rng.choice(live[L], k, replace=False))
                    plan.append((f"setnull{k}", m["name"], L, us, add(B.zero_spec(L, us, m.get("scope"))), None))
    keys = list(jobs)
    res = dict(zip(keys, r.many(s, [jobs[k] for k in keys])))
    eff = {k: B.effects(base, st, nm) for k, st in res.items()}

    null_raw = {}
    for kind, mn, L, us, k, _ in plan:
        if kind == "null" or kind.startswith("setnull"):
            size = 1 if kind == "null" else int(kind[7:])
            null_raw.setdefault(f"{mn}|{L}|{size}", []).append(abs(eff[k][mn]))
    nulls = {k: float(np.nanpercentile(v, 90)) for k, v in null_raw.items()}
    single_eff = {(mn, L, us[0]): eff[k][mn] for kind, mn, L, us, k, _ in plan if kind in ("single", "setmember")}
    layer_eff = {(mn, L): eff[k][mn] for kind, mn, L, us, k, _ in plan if kind == "layer"}

    cands, per_member = {}, {m["name"]: {"candidates": [], "layer_effect": {}, "explained_share": {}} for m in g["members"]}
    for kind, mn, L, us, k, extra in plan:
        if kind not in ("single", "set"):
            continue
        e = eff[k][mn]
        thr = nulls.get(f"{mn}|{L}|{len(us)}", nulls.get(f"{mn}|{L}|1", 0.0))
        min_eff = min_effect(T, member(g, mn), g)[0]
        beats = beats_null(e, thr, T["null_margin"], min_eff)
        info = {"effect": e, "null_p90": thr, "null_margin": T["null_margin"], "beats_null": beats,
                "all_effects_when_off_in_scope": {n: eff[k][n] for n in nm + ["return_frac"]}}
        if kind == "single":
            info["prescreen"] = extra
        else:
            sum_single = float(np.nansum([abs(single_eff.get((mn, L, u), np.nan)) for u in us]))
            ratio = abs(e) / sum_single if sum_single > 1e-9 else float("inf")
            info.update(singles={f"n{u}": single_eff.get((mn, L, u)) for u in us}, sum_abs_singles=sum_single,
                        superadditive_ratio=ratio, mean_corr=extra)
            beats = beats and ratio >= T["group_superadditive"]
            info["kept_as_set"] = beats
        cid = B.cand_id(L, us)
        row = cands.setdefault(cid, {"layer": L, "units": list(us), "kind": "set" if len(us) > 1 else "single",
                                     "by_member": {}})
        row["by_member"][mn] = info
        if beats:
            per_member[mn]["candidates"].append(cid)
    kept = {c: v for c, v in cands.items() if any(i["beats_null"] and i.get("kept_as_set", True)
                                                     for i in v["by_member"].values())}

    # all of a member's unit candidates in a layer off together (in scope). Gating ("can they move it"):
    # vs random sets of the same total size switched off the same way (random sets of that size already
    # rolled out for this member and layer are reused; at most --null-sets new ones). Information only:
    # vs the whole layer off (explained share; that saturates near -100%, so it is not a gate).
    jobs2, rand_keys = {}, {}
    rng2 = np.random.default_rng(2)
    for m in g["members"]:
        mn = m["name"]
        for L in layers:
            us = sorted({u for c in per_member[mn]["candidates"] if kept[c]["layer"] == L for u in kept[c]["units"]})
            if not us:
                continue
            jobs2[("joint", mn, L, 0)] = B.zero_spec(L, us, m.get("scope"))
            have = len(null_raw.get(f"{mn}|{L}|{len(us)}", []))
            for i in range(max(0, args.null_sets - have)):
                rs = sorted(int(x) for x in rng2.choice(live[L], len(us), replace=False))
                jobs2[("rand", mn, L, i)] = B.zero_spec(L, rs, m.get("scope"))
            rand_keys[(mn, L)] = len(us)
    res2 = dict(zip(jobs2, r.many(s, list(jobs2.values())))) if jobs2 else {}
    movable = {m["name"]: {} for m in g["members"]}
    for (mn, L), k in rand_keys.items():
        e = B.effects(base, res2[("joint", mn, L, 0)], nm)[mn]
        rnd = list(null_raw.get(f"{mn}|{L}|{k}", [])) + [abs(B.effects(base, st, nm)[mn])
                                                          for key, st in res2.items() if key[:3] == ("rand", mn, L)]
        p90 = float(np.nanpercentile(rnd, 90)) if np.isfinite(rnd).any() else float("nan")
        movable[mn][L] = {"joint_effect": e, "units_off": k, "random_p90": p90, "n_random": len(rnd),
                          "beats_random": bool(np.isfinite(e) and np.isfinite(p90) and abs(e) > p90)}
        le = layer_eff[(mn, L)]
        per_member[mn]["explained_share"][L] = e / le if abs(le) > 1e-9 else float("nan")
    for mn in per_member:
        per_member[mn]["movable"] = movable[mn]
    for mn in per_member:
        per_member[mn]["layer_effect"] = {L: layer_eff[(mn, L)] for L in layers}
        per_member[mn]["candidates"].sort(key=lambda c: -abs(kept[c]["by_member"][mn]["effect"]))

    out = {"seeds": "screen", "baseline": {n: base.get(f"beh_{n}") for n in nm} | {"return": base["mean_return"]},
           "nulls": nulls, "members": per_member, "candidates": kept,
           "weights": policy_hash(pol)}
    (gdir / "candidates.json").write_text(json.dumps(B._plain(out), indent=1))

    checks = {}
    for mn, v in per_member.items():
        checks[f"has_candidate:{mn}"] = B.chk(len(v["candidates"]), ">= 1", len(v["candidates"]) >= 1)
        mv = v["movable"]

        def margin(L):
            x = mv[L]
            ok = np.isfinite(x["joint_effect"]) and np.isfinite(x["random_p90"])
            return abs(x["joint_effect"]) - x["random_p90"] if ok else -np.inf
        best_L = max(mv, key=margin, default=None)
        checks[f"movable:{mn}"] = B.chk(
            {"layer": best_L, **{k: mv[best_L][k] for k in ("joint_effect", "random_p90", "units_off", "n_random")}}
            if best_L else "no unit candidates",
            "all unit candidates of a layer off together (in scope) move the metric > p90 of random sets of the same size",
            any(x["beats_random"] for x in mv.values()))
    checks["size:candidates"] = B.chk(len(kept), f"<= {T['max_candidates']}", len(kept) <= T["max_candidates"])
    info = {"explained_share": {mn: {L: (round(x, 3) if np.isfinite(x) else None) for L, x in v["explained_share"].items()}
                                for mn, v in per_member.items()},
            "layer_effect": {mn: {L: round(x, 3) for L, x in v["layer_effect"].items()} for mn, v in per_member.items()},
            "note": "explained share = candidates' joint effect / whole layer off (both in scope); information only: "
                    "the whole layer off saturates near -100%, so the share is small or odd even for real candidates"}
    passed = all(c["ok"] for c in checks.values())
    fails = [k for k, c in checks.items() if not c["ok"]]
    if passed:
        nxt = f"subsets --group {g['name']}"
    else:
        h = []
        if any(f.startswith("has_candidate") or f.startswith("movable") for f in fails):
            h.append("the unit candidates can't move it beyond random (or there are none): make a direction card "
                     "(`probe --variable V --layer L --group G --member M --cand D.<name> --save`), try a lower --min-corr "
                     "for larger sets or more --top; if still nothing, `gap --group G --unit <member> --reason ...` and continue")
        if "size:candidates" in fails:
            h.append("too many candidates: the group is too large; back to step 1 and split it")
        nxt = "; ".join(h)
    B.record(gdir, "2_localize", passed, checks, nxt, {"info": info})
    return {"passed": passed, "failed": fails, "next": nxt,
            "members": {mn: {"candidates": [{"id": c, "effect": round(kept[c]["by_member"][mn]["effect"], 3),
                                             "kind": kept[c]["kind"]} for c in v["candidates"]],
                             "movable": B._plain(v["movable"])}
                        for mn, v in per_member.items()},
            "nulls_p90": {k: round(v, 4) for k, v in nulls.items()}, "checks": checks, "info": info}


# ---------------------------------------------------------------- step 2b

def subsets(ctx, args):
    T = ctx["T"]
    gdir, g, r = open_group(ctx, args.group, ["2_localize"], args.force_reason)
    cj = cand_json(gdir)
    mem = {mn: set(v["candidates"]) for mn, v in cj["members"].items()}
    ms = list(mem)
    parent = {m: m for m in ms}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            if len(mem[a] & mem[b]) >= T["subset_link_min"]:
                parent[find(a)] = find(b)
    groups = {}
    for m in ms:
        groups.setdefault(find(m), []).append(m)
    subs = {}
    for i, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[1])):
        subs[f"S{i + 1}"] = {"members": members, "candidates": sorted(set().union(*[mem[m] for m in members]))}
    where = {}
    for sid, v in subs.items():
        for c in v["candidates"]:
            where.setdefault(c, []).append(sid)
    crossing = {c: w for c, w in where.items() if len(w) > 1}
    checks = {"all_assigned": B.chk(len(where), f"== {len(cj['candidates'])}", len(where) == len(cj["candidates"])),
              "crossing_listed": B.chk(len(crossing), "listed", True)}
    for sid, v in subs.items():
        checks[f"size:{sid}"] = B.chk(len(v["candidates"]), f"<= {T['subset_max_candidates']}",
                                      len(v["candidates"]) <= T["subset_max_candidates"])
    passed = all(c["ok"] for c in checks.values())
    fails = [k for k, c in checks.items() if not c["ok"]]
    retired = B.retire_orphan_cards(gdir, set(cj["candidates"]))
    if passed or args.force_reason:
        # cards are written only for a subset split that will be used (a failed split leaves no files behind)
        for c, row in cj["candidates"].items():
            card = B.load_card(gdir, c) or {"id": c}
            card.update(layer=row["layer"], units=row["units"], kind=row["kind"], subsets=where.get(c, []),
                        localize={mn: {"effect": i["effect"], "beats_null": i["beats_null"]} for mn, i in row["by_member"].items()})
            B.write_yaml(B.card_path(gdir, c), card)
        B.write_yaml(gdir / "subsets.yaml", {"subsets": subs, "crossing_candidates": crossing,
                                             "link_rule": f"members linked when they share >= {T['subset_link_min']} candidates"})
    nxt = ("per subset, steps 3-5: check-rule --group G --member M --unit U (or set-type), then coupling, sensitivity"
           if passed else "a subset is too large: split the group (step 1) or raise --top/--min-corr selectivity in localize")
    B.record(gdir, "2b_subsets", passed, checks, nxt)
    _record_cards(gdir, g)
    return {"passed": passed, "failed": fails, "subsets": subs, "crossing": crossing, "next": nxt,
            "retired_cards": retired}


# ---------------------------------------------------------------- step 3

def check_mechanism(ctx, args, test=False):
    """Mechanism check for one unit, on one member's metric. Same tests as the old rule check, but the
    damage is the member metric's change (not return), so the rule is about this behavior."""
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, None if test else ["2b_subsets"], getattr(args, "force_reason", None))
    cj = cand_json(gdir)
    m = member(g, args.member)
    mn = m["name"]
    layer, units = B.parse_cand(args.unit)
    j = units[0]
    obs = bank.load(ctx["run"], "test" if test else "val", allow_test=test)["obs"]
    s = seeds(ctx, "test_rollouts" if test else "val_rollouts")
    train = bank.load(ctx["run"], "train")["obs"]
    _, acts, _ = forward(r.base, train)
    thr = args.threshold if getattr(args, "threshold", None) is not None else analysis.fire_threshold(acts[layer][:, j])
    nm = names(g)
    # every rollout this check needs, in ONE pool map (baseline, off everywhere, and off only where / unless the
    # condition holds, or the tonic replacement), instead of one map per spec; the reads below hit the cache
    off_spec = B.zero_spec(layer, [j])
    if getattr(args, "tonic", False):
        later = [[{"layer": layer, "op": "formula", "units": [j], "formula": args.strength}]]
    else:
        cond_ = args.matters_when or args.fires_when
        later = [[{**off_spec[0], "when": cond_}], [{**off_spec[0], "unless": cond_}]]
    r.many(s, [None, off_spec] + later)
    base_eps, off_eps = r.episodes(s), r.episodes(s, off_spec)
    base, off = r.stats(s), r.stats(s, B.zero_spec(layer, [j]))
    e_off = B.effects(base, off, nm)
    null = scoped_null(cj, mn, layer)
    p = B.paired_p_metric(base_eps, off_eps, mn)
    res, failed = {"member": mn, "unit": args.unit}, []
    res["behavioral"] = {"effect_off_everywhere": e_off[mn], "null_p90": null, "p": p,
                         "other_effects": {n: e_off[n] for n in nm + ["return_frac"] if n != mn}}
    if not (abs(e_off[mn]) > null and p < T["max_p"]):
        failed.append("behavioral")
    extra_states = 0
    if not test and (ctx["run"] / "bank" / "val_extra.npz").exists():
        ex = bank.load(ctx["run"], "val_extra")["obs"]          # optional top-up (armedit setup --extra-val-episodes N)
        obs, extra_states = np.concatenate([obs, ex]), int(len(ex))
    _, va, _ = forward(r.base, obs)
    fires = va[layer][:, j] > thr
    res["fires_frac"] = float(fires.mean())
    res["firing_states_val"] = int(fires.sum())
    res["val_states"] = {"total": int(len(obs)), "from_val_extra": extra_states}
    tonic = getattr(args, "tonic", False)
    if tonic:
        rep = r.stats(s, [{"layer": layer, "op": "formula", "units": [j], "formula": args.strength}])
        e_rep = B.effects(base, rep, nm)[mn]
        rec = 1 - e_rep / e_off[mn] if abs(e_off[mn]) > 1e-9 else 0.0
        res["replacement"] = {"effect_replaced": e_rep, "recovery": rec}
        if rec < T["replacement_recovery"]:
            failed.append("replacement")
    else:
        res["activation"] = {"mcc": B.mcc_of(args.fires_when, obs, task.variables, fires)}
        if res["activation"]["mcc"] < T["activation_mcc"]:
            failed.append("activation_mcc")
        if res["firing_states_val"] < T["min_firing_states"]:
            # passes/fails as computed, but the MCC rests on few firing states: report it as weak
            res["activation"].update(weak=True, weak_reason=(
                f"the unit fires on only {res['firing_states_val']} val states (< min_firing_states "
                f"{T['min_firing_states']}); `armedit setup --task ... --extra-val-episodes N` adds val states"))
        cond = args.matters_when or args.fires_when
        t = r.stats(s, [{**B.zero_spec(layer, [j])[0], "when": cond}])
        f = r.stats(s, [{**B.zero_spec(layer, [j])[0], "unless": cond}])
        et, ef = B.effects(base, t, nm)[mn], B.effects(base, f, nm)[mn]
        d = e_off[mn] if abs(e_off[mn]) > 1e-9 else 1e-9
        res["condition"] = {"tested": cond, "true_share": et / d, "false_share": ef / d,
                            "steps_condition_true": t["intervened_frac"]}
        if not (et / d >= T["condition_true_share"] and ef / d <= T["condition_false_share"]):
            failed.append("condition")
    typical = float(acts[layer][:, j][acts[layer][:, j] > thr].mean()) if (acts[layer][:, j] > thr).any() else 0.0
    res["push"] = readout_push(r.base, layer, j, typical, task.actions)
    res["passed"], res["failed"] = not failed, failed
    res["weak_checks"] = ["activation_mcc"] if (res.get("activation") or {}).get("weak") else []
    res = B._plain(res)
    if test:
        return res
    if args.save:
        card = B.load_card(gdir, args.unit) or {"id": args.unit, "layer": layer, "units": [j], "kind": "single"}
        mech = card.get("mechanism") or {}
        new = {"kind": "tonic" if tonic else ("multi_job" if args.matters_when else "neuron"),
               "fires_when": "always" if tonic else args.fires_when, "matters_when": args.matters_when,
               "strength": args.strength if tonic else None, "meaning": args.meaning,
               "fire_threshold": thr, "verified": res["passed"], "checks": res}
        mech[mn], took = B.keep_best(mech.get(mn), new, getattr(args, "replace", False))
        B.save_card(gdir, args.unit, "mechanism", mech, policy_hash(r.base), ctx.get("version"))
        res["saved_to"] = str(B.card_path(gdir, args.unit))
        if not took:
            res["kept_earlier_rule"] = {"fires_when": mech[mn].get("fires_when"), "verified": mech[mn].get("verified"),
                                        "why": "the earlier rule scored better; this attempt is in `attempts`. "
                                               "--replace to overwrite anyway"}
    _record_cards(gdir, g)
    return res


def set_type(ctx, args, test=False):
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, None if test else ["2b_subsets"], getattr(args, "force_reason", None))
    cj = cand_json(gdir)
    m = member(g, args.member)
    mn, sc = m["name"], m.get("scope")
    cid = args.cand
    layer, us = B.parse_cand(cid)
    s = seeds(ctx, "test_rollouts" if test else "val_rollouts")
    nm = names(g)
    base = r.stats(s)
    singles = r.many(s, [B.zero_spec(layer, [u], sc) for u in us])
    joint = r.stats(s, B.zero_spec(layer, us, sc))
    es = [B.effects(base, x, nm)[mn] for x in singles]
    ej = B.effects(base, joint, nm)[mn]
    sum_abs = float(np.nansum(np.abs(es)))
    ratio = abs(ej) / sum_abs if sum_abs > 1e-9 else float("inf")
    if ratio >= T["group_superadditive"]:
        kind = "redundant (OR): each covers for the others"
    elif all(abs(e) >= 0.7 * abs(ej) for e in es):
        kind = "AND-like: each member alone carries most of the effect"
    else:
        kind = "additive"
    null = scoped_null(cj, mn, layer, len(us))
    res = {"member": mn, "cand": cid, "type": kind, "joint_effect": ej, "singles": dict(zip([f"n{u}" for u in us], es)),
           "superadditive_ratio": ratio, "essential_members": [f"n{u}" for u, e in zip(us, es) if abs(e) >= 0.3 * abs(ej)],
           "set_null_p90": null}
    failed = [] if abs(ej) > null else ["joint_effect_vs_null"]
    if getattr(args, "fires_when", None):
        train = bank.load(ctx["run"], "train")["obs"]
        obs = bank.load(ctx["run"], "test" if test else "val", allow_test=test)["obs"]
        _, ta, _ = forward(r.base, train)
        _, va, _ = forward(r.base, obs)
        mean_t = ta[layer][:, us].mean(1)
        thr = analysis.fire_threshold(mean_t)
        res["activation"] = {"mcc": B.mcc_of(args.fires_when, obs, task.variables, va[layer][:, us].mean(1) > thr)}
        if res["activation"]["mcc"] < T["activation_mcc"]:
            failed.append("activation_mcc")
        res["fire_threshold"] = thr
    res["passed"], res["failed"] = not failed, failed
    res = B._plain(res)
    if test:
        return res
    if args.save:
        card = B.load_card(gdir, cid) or {"id": cid, "layer": layer, "units": us, "kind": "set"}
        mech = card.get("mechanism") or {}
        new = {"kind": "set", "type": kind, "fires_when": getattr(args, "fires_when", None),
               "meaning": args.meaning, "verified": res["passed"], "checks": res}
        mech[mn], took = B.keep_best(mech.get(mn), new, getattr(args, "replace", False))
        B.save_card(gdir, cid, "mechanism", mech, policy_hash(r.base), ctx.get("version"))
        res["saved_to"] = str(B.card_path(gdir, cid))
        if not took:
            res["kept_earlier_rule"] = {"fires_when": mech[mn].get("fires_when"), "verified": mech[mn].get("verified"),
                                        "why": "the earlier attempt scored better; --replace to overwrite anyway"}
    _record_cards(gdir, g)
    return res


def _record_cards(gdir, g):
    """Steps 3-5 are per candidate; their checkpoints summarize the cards so far. Current unit
    candidates (candidates.json), every direction card, every new-unit card and every input card count; a candidate
    recorded as a gap counts as done. An input card (I.<input>) needs no step 3: the first layer reads the input."""
    p = gdir / "candidates.json"
    current = set(json.loads(p.read_text())["candidates"]) if p.exists() else None
    cs = [c for c in B.cards(gdir) if current is None or c["id"] in current or _is_direction(c) or _is_new_unit(c)
          or _is_input(c)]
    if not cs:
        return
    gaps = B.read_yaml(gdir / "gaps.yaml", [])
    gapped = {x["unit"] for x in gaps}
    failure = failure_mode_ids(gaps)

    def closed(cid):          # what a recorded gap / failure-mode verdict stands in for
        return "failure_mode" if cid in failure else "gap"
    mech = {c["id"]: any(v.get("verified") for v in (c.get("mechanism") or {}).values()) for c in cs}
    has_mech = {c["id"]: bool(c.get("mechanism")) or c["id"] in gapped or _is_input(c) for c in cs}
    inputs = {c["id"] for c in cs if _is_input(c)}       # a raw input the first layer reads: no mechanism to find
    weak = [f"{c['id']}:{mn}:{w}" for c in cs for mn, v in (c.get("mechanism") or {}).items()
            for w in ((v.get("checks") or {}).get("weak_checks") or [])]
    B.record(gdir, "3_mechanism", all(has_mech.values()),
             {c: B.chk("verified" if mech[c] else "input: read directly by the first layer" if c in inputs else
                       ("saved, unverified" if c not in gapped and has_mech[c] else
                                                     (closed(c) if c in gapped else "missing")),
                       "a mechanism card (verified, or unverified with evidence), a gap, or a failure-mode verdict",
                       has_mech[c]) for c in mech},
             "coupling --group G --cand <id> for each candidate", {"weak_checks": weak} if weak else None)
    na = {c["id"]: f"not applicable: {_not_applicable(c)}" for c in cs if _not_applicable(c)}
    tag = {c["id"]: (c.get("coupling") or {}).get("tags") or na.get(c["id"]) or
           (closed(c["id"]) if c["id"] in gapped else None) for c in cs}
    B.record(gdir, "4_coupling", all(tag.values()),
             {c: B.chk(t, "tagged, a gap, a failure-mode verdict, or not applicable (a pure detector)", bool(t))
              for c, t in tag.items()},
             "sensitivity --group G --cand <id> for each candidate")
    sens = {c["id"]: c.get("sensitivity") or ({"safe_range": na[c["id"]]} if c["id"] in na else None) or
            ({"safe_range": closed(c["id"])} if c["id"] in gapped else None) for c in cs}
    B.record(gdir, "5_sensitivity", all(sens.values()),
             {c: B.chk((v or {}).get("safe_range"), "a dose curve, a gap, a failure-mode verdict, or not applicable "
                                                    "(a pure detector)", bool(v))
              for c, v in sens.items()},
             f"group-rulebook --group {g['name']}")


def failure_mode_ids(gaps):
    """Candidates closed with `verdict --kind failure_mode` (recorded in gaps.yaml with kind failure_mode)."""
    return {x["unit"] for x in gaps or [] if x.get("kind") == "failure_mode"}


def verdict(ctx, args):
    """Close a unit candidate without filling its mechanism / coupling / sensitivity: `--kind failure_mode` = switching
    it off moves the member only by breaking the task (success falls), so it is a failure mode, not an edit handle.
    Recorded in gaps.yaml (kind failure_mode) and on the card (`verdict`); counted as done in the step 3-5
    checkpoints and in group-rulebook's card checks; listed under `failure_modes` in rulebook.yaml."""
    gdir = B.group_dir(ctx["run"], args.group)
    g = B.load_group(gdir)
    if behavior_entry(g, args.cand) is not None:
        raise SystemExit(f"{args.cand} is a behavior of the group; a verdict closes a candidate (e.g. L1.n130). "
                         f"To give up on a member, `gap --group {args.group} --unit {args.cand} --reason ...`")
    members = [m.strip() for m in args.member.split(",")] if getattr(args, "member", None) else None
    for mn in members or []:
        member(g, mn)
    evidence = {}
    p = gdir / "candidates.json"
    if p.exists():
        row = json.loads(p.read_text()).get("candidates", {}).get(args.cand) or {}
        for mn, i in (row.get("by_member") or {}).items():
            allx = i.get("all_effects_when_off_in_scope") or {}
            evidence[mn] = {"effect_on_member": i.get("effect"),
                            "return_frac_when_off_in_scope": allx.get("return_frac"),
                            "other_effects": {k: v for k, v in allx.items() if k not in (mn, "return_frac")}}
    entry = {"unit": args.cand, "kind": args.kind, "reason": args.reason}
    if members:
        entry["members"] = members
    if evidence:
        entry["localize_evidence"] = B._plain(evidence)
    gaps = [x for x in B.read_yaml(gdir / "gaps.yaml", []) if x["unit"] != args.cand]
    B.write_yaml(gdir / "gaps.yaml", gaps + [entry])
    card = B.load_card(gdir, args.cand)
    if card is not None:
        card["verdict"] = {k: v for k, v in entry.items() if k != "unit"}
        B.write_yaml(B.card_path(gdir, args.cand), card)
    _record_cards(gdir, g)
    return {"group": g["name"], "cand": args.cand, "verdict": args.kind, "reason": args.reason,
            **({"members": members} if members else {}), **({"localize_evidence": B._plain(evidence)} if evidence else {}),
            "counts_as": "done in steps 3-5 and in group-rulebook's card checks; listed under failure_modes in rulebook.yaml",
            "next": "edit the member through a direction card (probe --save) or a new unit (design-unit) instead"}


# ---------------------------------------------------------------- step 4

def _direction(card, base=None):
    """A direction card's saved direction (from `probe --save`): layer, unit vector, mean, per-unit shift."""
    spec = json.loads(edit.at_base(card["direction_file"], base).read_text())
    v = np.asarray(spec["vector"], float)
    return spec["layer"], v / (np.linalg.norm(v) + 1e-12), np.asarray(spec.get("mean", np.zeros_like(v)), float), v


def _is_direction(card):
    return (card or {}).get("kind") == "direction"


def _is_new_unit(card):
    return (card or {}).get("kind") == "new_unit" or str((card or {}).get("id", "")).startswith("U.")


def _is_input(card):
    """An input card, I.<input>: a 0/1 input that flip_input edits."""
    return (card or {}).get("kind") == "input" or str((card or {}).get("id", "")).startswith("I.")


def _ensure_input_card(ctx, group, cand):
    """The I.<input> card of the group, created and saved when missing (no localize needed); None for other ids."""
    if not str(cand).startswith("I."):
        return None
    gdir = B.group_dir(ctx["run"], group)
    card = B.load_card(gdir, cand)
    if card:
        return card
    card = input_card(ctx["task"], cand, ctx["run"])
    if card["id"] != cand:
        raise SystemExit(f"the input card is {card['id']}, not {cand}")
    if not (gdir / "group.yaml").exists():
        raise SystemExit(f"no group {group!r} (write {gdir / 'group.yaml'} and run group-check first)")
    B.write_yaml(B.card_path(gdir, cand), card)
    return card


# ---------------------------------------------------------------- step 3 for new units (add_unit)

def _referenced_units(op):
    det = op.get("detector") or {}
    keys = list((det.get("terms") or {}).keys()) + ([det["gate"]] if det.get("gate") is not None else [])
    return [k for k in keys if isinstance(k, str) and k.startswith("U.")]


def unit_ops(gdir, task, pol, op, amount=None, prereq_amount=None, _seen=None, base=None):
    """The resolved ops that add a new unit: first every U.<name> its detector reads that the policy doesn't
    already have (from their cards, at their own default amount, or `prereq_amount`), then the unit itself
    (at its default amount, or `amount`)."""
    _seen = set() if _seen is None else _seen
    out = []
    for k in _referenced_units(op):
        if k in _seen or edit.find_added(pol, k)[1] is not None:
            continue
        c = B.load_card(gdir, k)
        if not c or not c.get("op"):
            raise SystemExit(f"the detector reads {k}, which is neither in the policy nor a new-unit card of this group "
                             f"(design it first: design-unit --name {k[2:]} ... --save)")
        _seen.add(k)
        out += unit_ops(gdir, task, pol, c["op"], prereq_amount, prereq_amount, _seen, base)
    own = resolve_add_unit(task, op, base)
    if amount is not None:
        own["amount"] = float(amount)
    return out + [own]


def _unit_refs(op):
    """U.<name> units an op reads: a shift's gate, an add_unit detector's terms and gate."""
    if op.get("op") == "add_unit":
        return _referenced_units(op)
    g = op.get("gate")
    return [g] if op.get("op") == "shift" and isinstance(g, str) and g.startswith("U.") else []


def with_gate_units(gdir, task, pol, subset, plan_ops, base=None):
    """`subset` (some of a plan's ops, or all of them) with the add_unit op of every U.<name> its ops read (a shift's
    gate, a detector's term or gate) that neither the policy nor the subset adds, inserted before its first use: taken
    from `plan_ops` (else the group's U.<name> card), at amount 0 (only its detector: the unit's own op is not in the
    subset, so its action stays off). Units the inserted op reads come first, the same way."""
    present = {o.get("name") for o in subset if o.get("op") == "add_unit"}
    out, added = [], set()

    def need(key):
        name = key[2:]
        if name in present or name in added or edit.find_added(pol, key)[1] is not None:
            return
        src = next((o for o in plan_ops if o.get("op") == "add_unit" and o.get("name") == name), None)
        if src is None:
            c = B.load_card(gdir, key)
            if not (c and c.get("op")):
                return            # nothing to add: applying the ops reports the missing unit as before
            src = resolve_add_unit(task, {**c["op"], "op": "add_unit", "name": name, "card": key}, base)
        added.add(name)
        for k in _unit_refs(src):
            need(k)
        out.append({**src, "amount": 0.0})

    for o in subset:
        for k in _unit_refs(o):
            need(k)
        out.append(o)
    return out


def _parse_spec(spec):
    p = Path(spec)
    try:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except OSError:
        pass
    return json.loads(spec)


def unit_s(pol, ops, obs):
    """Effective activity s of the LAST op's new unit on states (all ops at amount 0: only detectors matter)."""
    edited, _ = edit.apply(pol, [{**o, "amount": 0.0} for o in ops])
    _, acts, _ = forward(edited, obs)
    return np.asarray(edit.unit_activity(edited, acts, ops[-1]["name"]), float)


def unit_numbers(task, pol, ops, obs, intended):
    """How the LAST op's new unit behaves on states: effective activity s (all ops at amount 0: only the detector
    matters), share on (s > 0.5), MCC of on vs the intended condition, off-target and on-target rates."""
    from .conditions import eval_condition, mcc
    s = unit_s(pol, ops, obs)
    want = np.asarray(eval_condition(intended, variable_values(obs, task.variables)), bool)
    on = s > 0.5
    return {"states": int(len(obs)), "intended_share": float(want.mean()), "share_on": float(on.mean()),
            "mcc": float(mcc(want, on)),
            "off_target": float((s[~want] > 0.01).mean()) if (~want).any() else 0.0,
            "on_target": float(on[want].mean()) if want.any() else float("nan"),
            "transition_share": float(((s > 0.01) & (s < 0.99)).mean()),
            "mean_s_when_intended": float(s[want].mean()) if want.any() else float("nan")}, s


def _unit_design(ctx, pol, gdir, op, intended, split, allow_test=False):
    """The design check of one new unit on one state split: numbers + pass/fail (thresholds unit_min_mcc,
    unit_max_off_target)."""
    T = ctx["T"]
    ops = unit_ops(gdir, ctx["task"], pol, op, base=ctx.get("root"))
    obs = bank.load(ctx["run"], split, allow_test=allow_test)["obs"]
    nums, _ = unit_numbers(ctx["task"], pol, ops, obs, intended)
    failed = []
    if not nums["mcc"] >= T.get("unit_min_mcc", 0.9):
        failed.append("mcc")
    if not nums["off_target"] <= T.get("unit_max_off_target", 0.01):
        failed.append("off_target")
    return nums, failed


def existing_detectors(task, pol, obs, layer, condition, min_auc, scopes=()):
    """Reuse before adding: how well each EXISTING unit of `layer` alone detects `condition` (the new unit's
    intended fires-when): the single-unit AUC `probe` reports for a binary variable, on several state sets: the
    whole train bank, then each (scope, source) in `scopes` (the group members' scopes, --reuse-scope).
    Only units that fire ON where the condition holds (AUC >= 0.5) can be gated on (a gate multiplies by the unit's
    activity and can't be inverted): those with AUC >= min_auc are `existing` (best first); units that detect it by
    being OFF (1 - AUC >= min_auc) are listed as `anti_detectors`, for information only. The condition is read the
    way every condition is (eval_condition): a non-boolean value counts as true where it is nonzero; a set where it
    can't be evaluated, or is constant (always / never true), is skipped with the reason."""
    from sklearn.metrics import roc_auc_score
    from .conditions import eval_condition
    out = {"condition": condition, "layer": layer, "states": "train", "threshold": float(min_auc), "sets": []}
    vals = variable_values(obs, task.variables)
    A = np.asarray(forward(pol, obs)[1][layer], float)
    seen = set()
    for scope, source in [(None, "whole train bank")] + list(scopes):
        if scope in seen:
            continue
        seen.add(scope)
        st = {"scope": scope, "source": source}
        out["sets"].append(st)
        try:
            y = eval_condition(condition, vals)
            m = np.ones(len(obs), bool) if scope is None else eval_condition(scope, vals)
        except Exception as ex:                                              # noqa: BLE001
            st["skipped"] = f"the condition or scope can't be evaluated on the states: {type(ex).__name__}: {ex}"
            continue
        y, X = y[m], A[m]
        st["states"] = int(m.sum())
        if y.all() or not y.any():
            st["skipped"] = (f"the condition is {'always' if y.all() else 'never'} true on these "
                             f"{int(m.sum())} train states")
            continue
        on, off = [], []
        for k in range(X.shape[1]):
            if X[:, k].std() <= 0:
                continue
            a = float(roc_auc_score(y, X[:, k]))
            (on if a >= 0.5 else off).append({"unit": f"n{k}", "auc": round(max(a, 1 - a), 4), "scope": scope})
        on.sort(key=lambda r: -r["auc"])
        off.sort(key=lambda r: -r["auc"])
        st["best"] = on[0] if on else None
        st["existing"] = [r for r in on if r["auc"] >= min_auc]
        st["anti_detectors"] = [r for r in off if r["auc"] >= min_auc]
    ok = [st for st in out["sets"] if "skipped" not in st]
    bests = [st["best"] for st in ok if st.get("best")]
    out["best"] = max(bests, key=lambda r: r["auc"]) if bests else None
    out["existing"] = sorted([r for st in ok for r in st["existing"]], key=lambda r: -r["auc"])
    out["anti_detectors"] = sorted([r for st in ok for r in st["anti_detectors"]], key=lambda r: -r["auc"])
    if out["anti_detectors"]:
        out["anti_detectors_note"] = ("these units detect the condition by being OFF where it holds; a gate multiplies "
                                      "by activity, so they can't gate it (information only)")
    return out


def detector_gate_scope(task, gdir, below, gate):
    """(scope, source) for the reuse check: where a detector's gate is on. An input gate that is also a 0/1 variable
    (`holding`) -> "holding == 1"; a U.<name> gate -> that card's intended condition; else None (a hidden-unit gate
    has no condition over the variables)."""
    if gate is None:
        return None
    if isinstance(gate, str) and gate.startswith("U."):
        c = B.load_card(gdir, gate) or {}
        return (c["intended"], f"the detector's gate {gate} (its intended condition)") if c.get("intended") else None
    if below != "input":
        return None
    name = gate
    if not (isinstance(gate, str) and gate in task.inputs):
        try:
            name = task.inputs[int(gate)]
        except (ValueError, TypeError, IndexError):
            return None
    v = task.variables.get(name)
    return (f"{name} == 1", f"the detector's gate {name}") if v and v[1] == "binary" else None


def design_unit(ctx, args):
    """Step 3 for a new unit (zero rollouts): does the detector switch the unit on exactly where the intended
    condition holds? Train and val states; checks on val."""
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, ["1_group"], args.force_reason)
    pol = r.base
    spec = _parse_spec(args.spec)
    if isinstance(spec, list):
        raise SystemExit("--spec is ONE add_unit op (detector, action, amount); units its detector reads are "
                         "their own cards (U.<name>)")
    name = args.name[2:] if args.name.startswith("U.") else args.name
    spec = {**spec, "op": "add_unit", "name": name}
    spec.setdefault("amount", 1.0)
    cid = f"U.{name}"
    if edit.find_added(pol, name)[1] is not None:
        raise SystemExit(f"{cid} is already part of the policy (an accepted edit); choose another name")
    ops = unit_ops(gdir, task, pol, spec, base=ctx.get("root"))
    own = ops[-1]
    L, below = own["layer"], _below_name(own["layer"])
    # structural: the detector reads only the layer below (a term or gate that doesn't resolve there fails),
    # and the edit leaves every existing weight as it was (it only appends rows and columns)
    struct, struct_err = {}, None
    try:
        e_def, log = edit.apply(pol, [{**o, "amount": 0.0} for o in ops[:-1]] + [own])
        row, b, M = edit.detector_row(edit.apply(pol, ops[:-1])[0], own)
        struct["reads"] = {(task.inputs[i] if below == "input" and i < len(task.inputs) else f"{below}.n{i}"): round(float(w), 6)
                           for i, w in enumerate(row) if w != 0}
        struct["bias"], struct["gate_strength"] = round(b, 6), M
        unchanged = True
        for k, (a, bb) in enumerate(zip(pol.layers, e_def.layers)):
            ro, co = a.weight.shape
            unchanged &= bool(torch_equal(a.weight.data, bb.weight.data[:ro, :co]) and torch_equal(a.bias.data, bb.bias.data[:ro]))
        struct["existing_weights_unchanged"] = unchanged
        struct["appended"] = log[-1]["appended"]
    except ValueError as ex:
        struct_err = str(ex)
    if struct_err:
        raise SystemExit(f"the add_unit spec doesn't apply: {struct_err}")
    scopes = [(m["scope"], f"member {m['name']} scope") for m in g.get("members", []) if m.get("scope")]
    dgate = (spec.get("detector") or {}).get("gate")
    gscope = detector_gate_scope(task, gdir, below, dgate)
    if gscope:
        scopes.append(gscope)
    if getattr(args, "reuse_scope", None):
        scopes.append((args.reuse_scope, "--reuse-scope"))
    reuse = existing_detectors(task, pol, bank.load(ctx["run"], "train")["obs"], L, args.intended,
                               T.get("existing_detector_auc", 0.95), scopes)
    if dgate is not None and not gscope:
        reuse["gate_scope_skipped"] = (f"the detector's gate {dgate} has no condition over the variables (a hidden "
                                       f"unit, or an input that isn't 0/1): not checked within it")
    if reuse.get("existing"):
        b = reuse["existing"][0]
        within = f" within {b['scope']}" if b["scope"] else ""
        msg = (f"{b['unit']} already detects {args.intended}{within} (AUC {b['auc']:.3f}): gate on {b['unit']} "
               f"(--gate {b['unit']})")
        if not args.force_reason:
            raise SystemExit(json.dumps({"refused": True, "reason": msg, "existing_detectors_checked": reuse,
                                         "how": f"reuse the existing unit (e.g. sensitivity --op shift --gate {b['unit']}), "
                                                "or re-run with --force-reason '<why a new unit>' (logged to decisions.md)"}))
        B.decision(gdir, f"design-unit {cid}: --force-reason overrode the reuse-before-adding gate "
                         f"(existing_detector_auc {reuse['threshold']}: {msg}): {args.force_reason}")
        reuse["forced"] = args.force_reason
    train, _ = unit_numbers(task, pol, ops, bank.load(ctx["run"], "train")["obs"], args.intended)
    val_obs = bank.load(ctx["run"], "val")["obs"]
    val, s_val = unit_numbers(task, pol, ops, val_obs, args.intended)
    # where s == 0 the new unit's outgoing weights are multiplied by 0: the outputs there are those of the
    # original network (prerequisite units at amount 0, this one at its default amount)
    raw0, _, _ = forward(pol, val_obs)
    raw1, _, _ = forward(e_def, val_obs)
    silent = s_val <= 0
    d = np.abs(raw1 - raw0).max(1)
    silent_info = {"silent_states_val": int(silent.sum()),
                   "max_output_change_where_silent": float(d[silent].max()) if silent.any() else 0.0,
                   "mean_output_change_where_on": float(d[s_val > 0.5].mean()) if (s_val > 0.5).any() else 0.0,
                   "at_amount": own["amount"]}
    # a 0/1 gate must be exactly 1 when on (gate_strength M multiplies any shortfall)
    det = own.get("detector") or {}
    if det.get("gate") is not None:
        tr_obs = bank.load(ctx["run"], "train")["obs"]
        pre = edit.apply(pol, [{**o, "amount": 0.0} for o in ops[:-1]])[0]
        _, acts, _ = forward(pre, tr_obs)
        gk = det["gate"]
        gv = (edit.unit_activity(pre, acts, gk) if str(gk).startswith("U.") else
              (tr_obs[:, int(gk)] if below == "input" else acts[below][:, int(gk)]))
        gv = np.asarray(gv, float)
        struct["gate_values_not_0_or_1"] = float(((np.abs(gv) > 1e-6) & (np.abs(gv - 1) > 1e-6)).mean())
    checks = {
        "mcc": B.chk(val["mcc"], f">= {T.get('unit_min_mcc', 0.9)} (on = s > 0.5 vs the intended condition, val)",
                     val["mcc"] >= T.get("unit_min_mcc", 0.9)),
        "off_target": B.chk(val["off_target"], f"<= {T.get('unit_max_off_target', 0.01)} (share of val states where the "
                                               f"intended condition is false with s > 0.01)",
                            val["off_target"] <= T.get("unit_max_off_target", 0.01)),
        "reads_layer_below": B.chk({"layer": L, "reads": below, "existing_weights_unchanged": struct["existing_weights_unchanged"]},
                                   f"the detector reads only {below}; existing weights untouched (rows/columns appended)",
                                   struct["existing_weights_unchanged"]),
    }
    if "gate_values_not_0_or_1" in struct:
        checks["gate_binary"] = B.chk(struct["gate_values_not_0_or_1"],
                                      "the gate is exactly 0 or 1 (else set detector.gate_strength yourself)",
                                      struct["gate_values_not_0_or_1"] <= 0.01)
    passed = all(c["ok"] for c in checks.values())
    fails = [k for k, c in checks.items() if not c["ok"]]
    res = {"unit": cid, "layer": L, "reads": below, "intended": args.intended,
           "shape": det.get("shape", "step"), "action": next(iter(own["action"])), "default_amount": own["amount"],
           "train": train, "val": val, "structure": struct, "silent_check": silent_info,
           "existing_detectors_checked": reuse,
           "checks": checks, "passed": passed, "failed": fails,
           "why_it_is_safe_where_silent": (
               "where s = 0 the new unit's outgoing weights are multiplied by 0 and no existing weight changed, so the "
               "network computes exactly what it did before; off_target bounds how often s is non-zero outside the "
               "intended condition, and max_output_change_where_silent shows it on the val states")}
    if len(ops) > 1:
        res["prerequisite_units"] = [o["name"] for o in ops[:-1]]
    if passed:
        res["next"] = (f"coupling --group {g['name']} --cand {cid}; sensitivity --group {g['name']} --cand {cid} --op add_unit "
                       f"--grid <amounts>")
    else:
        h = []
        if "mcc" in fails or "off_target" in fails:
            h.append("adjust the detector: terms/bias/sharpness (a sharper step, a margin in the bias so it switches on "
                     "inside the condition), a gate, or an AND of L1 units in L2; check the condition is visible in the "
                     "current observation")
        if "gate_binary" in fails:
            h.append("the gate is not exactly 0/1: gate on a raw 0/1 input or a step U.<name> unit, or set gate_strength")
        res["next"] = "; ".join(h)
    if args.save:
        mn = args.member or (g["members"][0]["name"] if len(g["members"]) == 1 else None)
        if not mn:
            raise SystemExit(f"--save needs --member (members: {[m['name'] for m in g['members']]})")
        member(g, mn)
        card = B.load_card(gdir, cid) or {"id": cid}
        card.update(kind="new_unit", layer=L, op=spec, intended=args.intended, existing_detectors_checked=reuse)
        mech = card.get("mechanism") or {}
        mech[mn] = {"kind": "new_unit", "verified": passed, "meaning": args.meaning, "intended": args.intended,
                    "checks": B._plain({"passed": passed, "failed": fails, "train": train, "val": val,
                                        "checks": checks, "silent_check": silent_info})}
        card["mechanism"] = mech
        card.setdefault("weights", {})["mechanism"] = policy_hash(pol)
        if ctx.get("version"):
            card.setdefault("version", {})["mechanism"] = ctx["version"]
        B.write_yaml(B.card_path(gdir, cid), card)
        res["saved_to"] = str(B.card_path(gdir, cid))
        _record_cards(gdir, g)
    return B._plain(res)


def torch_equal(a, b):
    import torch
    return a.shape == b.shape and bool(torch.equal(a, b))


def direction_null_vectors(layer, n, n_null, rng):
    """(vectors, null_kind) for a direction card's coupling null. Hidden layers: random dense directions. The input
    layer: single input dimensions (every one when there are at most max(n_null, 64), else a random sample of
    n_null), as `probe` does there: raw inputs are separate quantities, so a dense mix of them is no fair null."""
    if layer == "input":
        dims = np.arange(n) if n <= max(n_null, 64) else rng.choice(n, n_null, replace=False)
        return [np.eye(n)[int(i)] for i in dims], "single_input_dims"
    return [rng.standard_normal(n) for _ in range(n_null)], "random_dense_directions"


def coupling_effect_fields(card, e, how):
    """`effects` = the change of every behavior under what `how` says was done. Unit and direction cards also keep the
    older name effects_off_everywhere (switched off / removed); a new unit is ADDED and an input is FLIPPED, so they
    have only `effects`."""
    out = {"effects": e, "how": how}
    if not (_is_new_unit(card) or _is_input(card)):
        out["effects_off_everywhere"] = e
    return out


PURE_DETECTOR = "pure detector: amount 0 changes nothing downstream (silent_check)"


def _pure_detector(gdir, task, pol, card, base=None):
    """A new-unit card whose default amount (or action vector) is 0: it changes nothing by itself."""
    if not _is_new_unit(card) or not card.get("op"):
        return False
    if float(card["op"].get("amount", 1.0)) == 0.0:
        return True
    ops = unit_ops(gdir, task, pol, card["op"], base=base)
    try:
        _, vec = edit.unit_action(edit.apply(pol, [{**o, "amount": 0.0} for o in ops[:-1]])[0], ops[-1])
    except ValueError:
        return False
    return not np.linalg.norm(vec) > 0


def _op_hash(op):
    import hashlib
    return hashlib.sha1(json.dumps(op, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _not_applicable(card):
    """The reason coupling / sensitivity don't apply to this card (a pure detector whose coupling recorded it, with
    the card's add_unit op unchanged since: same op hash), or None."""
    cp = card.get("coupling") or {}
    if cp.get("not_applicable") and _is_new_unit(card) and cp.get("op_hash") == _op_hash(card.get("op")):
        return cp["not_applicable"]
    return None


def coupling(ctx, args):
    task, T = ctx["task"], ctx["T"]
    null_kind = None
    card = B.load_card(B.group_dir(ctx["run"], args.group), args.cand) or {}
    # a new unit or an input card doesn't come from localize: its prerequisite is the group definition (step 1)
    unit_free = _is_new_unit(card) or _is_input(card) or str(args.cand).startswith("I.")
    gdir, g, r = open_group(ctx, args.group, ["1_group"] if unit_free else ["2b_subsets"], args.force_reason)
    card = _ensure_input_card(ctx, args.group, args.cand) or card
    pol = r.base
    if _is_new_unit(card) and card.get("op") and _pure_detector(gdir, task, pol, card, ctx.get("root")):
        # amount 0 (or no action): the unit only detects (other ops gate on it); adding it changes nothing downstream
        out = {"cand": args.cand, "not_applicable": PURE_DETECTOR, "at_amount": float(card["op"].get("amount", 1.0)),
               "op_hash": _op_hash(card["op"])}
        B.save_card(gdir, args.cand, "coupling", out, policy_hash(pol), ctx.get("version"))
        _record_cards(gdir, g)
        return out
    s = seeds(ctx, "screen")
    nm = names(g)
    rng = np.random.default_rng(1)
    train = bank.load(ctx["run"], "train")["obs"]
    _, acts, _ = forward(pol, train)
    base = r.stats(s)
    if _is_input(card):
        # the input flipped (amount 1: read as 1 - x) everywhere; null = each other 0/1 input flipped the same way
        flip = resolve_ops(task, [{"op": "flip_input", "input": card["input"], "amount": 1.0}], ctx["run"], ctx.get("root"))
        others = [i for i in binary_inputs(task, ctx["run"]) if i != flip[0]["input"]]
        rand_ops = [[{**flip[0], "input": i}] for i in others]
        st = r.many_edits(s, [flip] + rand_ops)
        layer, us = "input", []
        null_kind = "other_binary_inputs_flipped"
    elif _is_new_unit(card):
        if not card.get("op"):
            raise SystemExit(f"{args.cand} has no add_unit op: run design-unit --name {args.cand[2:]} ... --save first")
        # the unit added at its default amount everywhere; null = the same detector with random action vectors
        # of the same norm (push: over the outputs; shift: a random direction of the unit's layer)
        ops = unit_ops(gdir, task, pol, card["op"], base=ctx.get("root"))
        own, pre = ops[-1], ops[:-1]
        kind, vec = edit.unit_action(edit.apply(pol, pre)[0], own)
        if float(own.get("amount", 0)) == 0 or not np.linalg.norm(vec) > 0:
            raise SystemExit(f"{args.cand}'s default amount or action is 0: nothing to measure (set op.amount on the card)")
        rand_ops = []
        for _ in range(args.null):
            rv = rng.standard_normal(len(vec))
            rv = rv / np.linalg.norm(rv) * np.linalg.norm(vec)
            act = {"push": {str(i): float(x) for i, x in enumerate(rv)}} if kind == "push" else {"shift": {"vector": rv.tolist()}}
            rand_ops.append(pre + [{**own, "action": act}])
        st = r.many_edits(s, [ops] + rand_ops)
        layer, us = own["layer"], []
        fires_u = unit_s(pol, ops, train) > 0.5
    elif _is_direction(card):
        # a direction: remove it (mean-ablate along it) everywhere; null = random directions of the same layer
        layer, u, mu, _ = _direction(card, ctx.get("root"))

        def rm(vec):
            return [{"layer": layer, "op": "remove", "vector": [float(x) for x in vec], "mean": [float(x) for x in mu]}]
        rand, null_kind = direction_null_vectors(layer, len(u), args.null, rng)
        st = r.many(s, [rm(u)] + [rm(x) for x in rand])
    else:
        layer, us = B.parse_cand(args.cand)
        live = live_units(acts, layer)
        nulls_specs = [B.zero_spec(layer, rng.choice(live, len(us), replace=False)) for _ in range(args.null)]
        st = r.many(s, [B.zero_spec(layer, us)] + nulls_specs)
    e = B.effects(base, st[0], nm)
    nulls = {n: float(np.nanpercentile([abs(B.effects(base, x, nm)[n]) for x in st[1:]], 90)) if len(st) > 1 else 0.0
             for n in nm}
    mem_names = [m["name"] for m in g["members"]]
    drives = [n for n in mem_names if np.isfinite(e[n]) and abs(e[n]) > nulls[n]]
    nbs = [n for n in nm if n not in mem_names]
    tol = neighbor_tol(g, T)
    touched = [n for n in nbs if np.isfinite(e[n]) and abs(e[n]) > max(nulls[n], 0.0) and abs(e[n]) > 0.5 * tol.get(n, 0.1)]
    overlap, comp = {}, {}
    if _is_input(card):
        # where the input is 1 (train states) vs each behavior's scope
        on = train[:, int(card["input_index"])] > 0.5
        for b in g["members"] + g.get("neighbors", []):
            if b.get("scope"):
                msk = B.scope_mask(train, task.variables, b["scope"])
                overlap[b["name"]] = float((on & msk).sum() / max(on.sum(), 1))
    elif _is_new_unit(card):
        # where the new unit is on (s > 0.5, train states) vs each behavior's scope
        for b in g["members"] + g.get("neighbors", []):
            if b.get("scope"):
                msk = B.scope_mask(train, task.variables, b["scope"])
                overlap[b["name"]] = float((fires_u & msk).sum() / max(fires_u.sum(), 1))
    elif not _is_direction(card):
        # firing overlap with each behavior's scope (train states)
        a = acts[layer][:, us].mean(1)
        fires = a > analysis.fire_threshold(a)
        for b in g["members"] + g.get("neighbors", []):
            if b.get("scope"):
                msk = B.scope_mask(train, task.variables, b["scope"])
                overlap[b["name"]] = float((fires & msk).sum() / max(fires.sum(), 1))
        # compensation: weaken the candidate in closed loop; do other candidates fire harder?
        others = [c for c in (B.read_yaml(gdir / "subsets.yaml", {}).get("subsets") or {}).values() if args.cand in c["candidates"]]
        other_ids = sorted({c for sub in others for c in sub["candidates"] if c != args.cand})
        if other_ids:
            ss = s[:args.comp_episodes]
            weak = [{"layer": layer, "op": "scale", "units": [int(u) for u in us], "factor": 0.6}]
            S0 = np.concatenate([x["_states"] for x in r.episodes(ss, record=True)])
            S1 = np.concatenate([x["_states"] for x in r.episodes(ss, weak, record=True)])
            _, A0, _ = forward(pol, S0)
            _, A1, _ = forward(pol, S1, weak)
            for c in other_ids:
                if c.startswith(("D.", "U.", "I.")):
                    continue
                L2, u2 = B.parse_cand(c)
                m0, m1 = float(A0[L2][:, u2].mean()), float(A1[L2][:, u2].mean())
                comp[c] = (m1 - m0) / m0 if m0 > 1e-9 else 0.0
    compensated_by = [c for c, v in comp.items() if v >= T["compensation_rise"]]
    tags = []
    if len(drives) > 1:
        tags.append("shared")
    if touched:
        tags.append("entangled")
    if compensated_by:
        tags.append("compensated")
    if not tags:
        tags.append("clean")
    if _is_input(card):
        how = ("input flipped (amount 1: the first layer reads 1 - x) everywhere vs each other 0/1 input flipped the "
               "same way")
    elif _is_new_unit(card):
        null_kind = "random_action_vectors"
        how = "new unit added at its default amount everywhere vs the same detector with random action vectors of the same norm"
    elif _is_direction(card):
        how = ("direction removed (mean-ablated) everywhere vs " +
               ("single input dimensions removed the same way" if null_kind == "single_input_dims" else "random directions"))
    else:
        null_kind = "random_units"
        how = "units switched off everywhere vs random units"
    out = {"cand": args.cand, "tags": tags, "drives": drives, "touches_neighbors": touched,
           **coupling_effect_fields(card, e, how)}
    out.update({"null_p90_everywhere": nulls, "null_kind": null_kind, "n_null": len(st) - 1,
                "neighbor_tolerance": tol, "firing_overlap_with_scopes": overlap,
                "compensation_rise_when_weakened_x0.6": comp, "compensated_by": compensated_by})
    out = B._plain(out)
    if _is_input(card):
        out["at_amount"] = 1.0
        out["firing_overlap_note"] = "share of the states where the input is 1 inside each scope"
        if len(st) - 1 < 5:
            out["weak_null"] = (f"only {len(st) - 1} other 0/1 input(s) to flip as the null (< 5): 'drives' and "
                                 f"'touches_neighbors' rest on a thin comparison")
    if _is_new_unit(card):
        out["at_amount"] = float(card["op"].get("amount", 1.0))
        out["firing_overlap_note"] = "share of the states where the new unit is on (s > 0.5) inside each scope"
    B.save_card(gdir, args.cand, "coupling", out, policy_hash(pol), ctx.get("version"))
    _record_cards(gdir, g)
    if touched:
        out["note"] = ("touches neighbor(s) " + ", ".join(touched) +
                       ": if many candidates touch the same neighbor, suggest merging it into the group or linking groups")
    return out


# ---------------------------------------------------------------- step 5

DEFAULT_GRID = {"scale": "1.2,0.9,0.8,0.6,0.4", "flip_input": "0,0.25,0.5,0.75,1"}
CENTER = {"scale": 1.0, "bias": 0.0, "shift": 0.0, "add_unit": 0.0, "flip_input": 0.0}
VALUE_KEY = {"scale_out": "scale", "scale_unit": "scale", "bias": "delta", "shift": "amount", "add_unit": "amount",
             "flip_input": "amount"}


def gate_typical_activity(a):
    """A gate's typical activity when it is on (sensitivity's gate_norm): the mean of its activity over the states
    where it fires (above analysis.fire_threshold); nan when it never fires."""
    a = np.asarray(a)
    on = a > analysis.fire_threshold(a)
    return float(a[on].mean()) if on.any() else float("nan")


def sensitivity(ctx, args):
    """Dose curve for one candidate and one kind of edit:
        scale  multiply its push (readout weights onto the target outputs, or all outgoing weights)
        bias   shift its firing threshold (units only)
        shift  move along a direction card's direction by `amount` (in the probed variable's units),
               optionally gated by one unit/input of that layer (--gate), or by a new-unit card U.<name> of the
               group (its add_unit op applied first at amount 0, then the shift gated by it)
        add_unit  a new-unit card (design-unit): the unit's action amount (`value` = amount; 0 = no effect)
        flip_input  an input card I.<input> (a 0/1 input; made here when missing): the first layer reads the input as
               x + amount (1 - 2x) (0 = no change, 1 = reads 1 - x); default grid 0,0.25,0.5,0.75,1"""
    task, T = ctx["task"], ctx["T"]
    card = B.load_card(B.group_dir(ctx["run"], args.group), args.cand) or {}
    is_inp = _is_input(card) or str(args.cand).startswith("I.")
    gdir, g, r = open_group(ctx, args.group, ["1_group"] if (_is_new_unit(card) or is_inp) else ["2b_subsets"],
                            args.force_reason)
    if is_inp and args.op not in (None, "flip_input"):
        raise SystemExit("an input card (I.<input>) is edited with --op flip_input")
    if args.op == "flip_input" and not is_inp:
        raise SystemExit("--op flip_input goes with an input card: --cand I.<input> (a 0/1 input, e.g. I.holding)")
    if is_inp:
        card = _ensure_input_card(ctx, args.group, args.cand)
    pol = r.base
    cj = cand_json(gdir) if not (_is_direction(card) or _is_new_unit(card) or is_inp) else None
    kind = args.op or ("shift" if _is_direction(card) else "add_unit" if _is_new_unit(card)
                       else "flip_input" if is_inp else "scale")
    if kind == "flip_input" and args.gate is not None:
        raise SystemExit("--gate is for shift; flip_input has no gate")
    if (kind == "add_unit") != _is_new_unit(card):
        raise SystemExit("--op add_unit goes with a new-unit card (U.<name>, made by design-unit --save), and a "
                         "new-unit card is edited with --op add_unit")
    if kind == "add_unit" and args.gate is not None:
        raise SystemExit("--gate is for shift; a new unit's own detector is its gate")
    if kind == "add_unit" and not card.get("op"):
        raise SystemExit(f"{args.cand} has no add_unit op: run design-unit --name {args.cand[2:]} ... --save first")
    if kind == "shift" and not _is_direction(card):
        raise SystemExit("--op shift needs a direction card: `probe --variable V --layer L --group G --member M --cand D.<name> --save`")
    if kind in ("scale", "bias") and _is_direction(card):
        raise SystemExit("a direction card is edited with --op shift")
    if kind not in DEFAULT_GRID and not args.grid:
        raise SystemExit(f"--op {kind} needs --grid: the values to try (bias: deltas; shift: amounts in the variable's units; "
                         f"add_unit: action amounts)")
    grid = [float(x) for x in (args.grid or DEFAULT_GRID[kind]).split(",")]
    if kind == "flip_input" and not all(0.0 <= v <= 1.0 for v in grid):
        raise SystemExit(f"flip_input amounts lie in [0, 1], got --grid {args.grid}")
    if is_inp:
        layer, us = "input", []
    elif _is_direction(card):
        layer, us = card["direction_layer"], []
    elif _is_new_unit(card):
        layer, us = card["layer"], []
    else:
        layer, us = B.parse_cand(args.cand)
    outs = [task.actions.index(o) for o in args.outputs.split(",")] if args.outputs else card_targets(task, g, card)
    gate_ops, gate_unit = [], None
    if kind == "shift" and isinstance(args.gate, str) and args.gate.startswith("U."):
        # a gate that is a new unit of this group (design-unit): its add_unit op (and any unit its detector reads)
        # is applied first at amount 0 (only its detector: it gates, its own action stays off) and the shift is gated
        # by it, as `run` resolves a U.<name> gate (resolve_unit_gates)
        ucard = B.load_card(gdir, args.gate)
        if not (_is_new_unit(ucard) and (ucard or {}).get("op")):
            avail = sorted(c["id"] for c in B.cards(gdir) if _is_new_unit(c) and c.get("op"))
            raise SystemExit(f"--gate {args.gate}: no new-unit card {args.gate} with an add_unit op in group {g['name']} "
                             f"(design-unit --name {args.gate[2:]} ... --save); new-unit cards here: "
                             f"{', '.join(avail) if avail else 'none'}")
        if ucard.get("layer") != layer:
            raise SystemExit(f"--gate {args.gate}: that new unit is in {ucard.get('layer')}, the direction in {layer}; a "
                             f"shift is gated by a unit of its own layer")
        gate_ops = unit_ops(gdir, task, pol, ucard["op"], amount=0.0, prereq_amount=0.0, base=ctx.get("root"))
        gate_unit = {"card": args.gate, "layer": layer, "amount": 0.0,
                     "note": "U unit's own action at amount 0; the combined plan is checked by plan-check additivity "
                             "and edit-check"}
        gate = args.gate
    else:
        gate = _unit_index(task, layer, args.gate) if args.gate is not None else None
    gate_norm = None
    if gate_unit is not None:
        gate_norm = gate_typical_activity(unit_s(pol, gate_ops, bank.load(ctx["run"], "train")["obs"]))
        if not (np.isfinite(gate_norm) and gate_norm > 0):
            raise SystemExit(f"gate {args.gate} is never on in the train states (typical activity {gate_norm}); pick another gate")
    elif gate is not None:
        # the gate's typical activity when on: amounts are then in the variable's units while the gate is on
        train = bank.load(ctx["run"], "train")["obs"]
        gate_norm = gate_typical_activity(train[:, gate] if layer == "input" else forward(pol, train)[1][layer][:, gate])
        if not (np.isfinite(gate_norm) and gate_norm > 0):
            raise SystemExit(f"gate {args.gate} is never on in the train states (typical activity {gate_norm}); pick another gate")
    s = seeds(ctx, "select")
    nm = names(g)
    base = r.stats(s)
    tol = neighbor_tol(g, T)
    sides = neighbor_sides(g)
    mem_names = [m["name"] for m in g["members"]]

    def make_ops(units, v):
        if kind == "scale":
            return ops_for(pol, task, layer, units, outs, v)
        if kind == "bias":
            return [{"op": "bias", "layer": layer, "unit": int(u), "delta": float(v)} for u in units]
        if kind == "add_unit":
            ops = unit_ops(gdir, task, pol, card["op"], amount=v, base=ctx.get("root"))
            ops[-1]["card"] = args.cand
            return ops
        if kind == "flip_input":
            return resolve_ops(task, [{"op": "flip_input", "input": card["input"], "amount": float(v),
                                       "card": args.cand}], ctx["run"], ctx.get("root"))
        op = {"op": "shift", "layer": layer, "vector": {"file": card["direction_file"]},
              "amount": float(v), "gate": gate, "card": args.cand}
        if gate_norm is not None:
            op["gate_norm"] = gate_norm
        return [dict(o) for o in gate_ops] + resolve_ops(task, [op], ctx["run"], ctx.get("root"))

    def usable_threshold(mn):
        if _is_direction(card) or _is_new_unit(card) or is_inp:
            return min_effect(T, member(g, mn), g)[0]
        # unit cards: beyond the scoped null; an explicit min_effect, or (absolute members) the absolute default
        m = member(g, mn)
        floor = min_effect(T, m, g)[0] if (m.get("min_effect") is not None or m.get("change") == "absolute") else 0.0
        return max(scoped_null(cj, mn, layer, 1), floor)

    redef = _parse_redefines(getattr(args, "redefines", None))
    seen = B.outcome_names(base)

    def curve(units):
        edits = [make_ops(units, v) for v in grid]
        rows = []
        for v, ops, st in zip(grid, edits, r.many_edits(s, edits)):
            seen.update(B.outcome_names(st))
            e = B.effects(base, st, nm)
            nb = {n: e[n] for n in nm if n not in mem_names}
            ok = B.safe(st, base, T, nb, tol, redefines=redef, neighbor_sides=sides)
            usable = [mn for mn in mem_names if ok and np.isfinite(e[mn]) and abs(e[mn]) > usable_threshold(mn)]
            lost = max(1 - e["return_frac"], 0.01)
            rows.append({"value": v, "safe": ok, "usable_for": usable,
                         "member_change": {mn: e[mn] for mn in mem_names},
                         "neighbor_change": nb, "return_frac": e["return_frac"],
                         "bad_outcomes": B.outcome_changes(base, st),
                         "efficiency": {mn: abs(e[mn]) / lost if np.isfinite(e[mn]) else None for mn in mem_names},
                         "ops": ops})
        return rows

    def safe_range(rows):
        c = CENTER[kind]
        below = sorted([x for x in rows if x["value"] < c], key=lambda x: -x["value"])
        above = sorted([x for x in rows if x["value"] > c], key=lambda x: x["value"])
        lo = hi = c
        for x in below:
            if not x["safe"]:
                break
            lo = x["value"]
        for x in above:
            if not x["safe"]:
                break
            hi = x["value"]
        return [lo, hi]

    rows = curve(us)
    flipped_range = None
    if kind == "flip_input":
        # the safe interval that ends at the full flip (amount 1), walking down from it; intermediate amounts (the
        # input read as ~0.5, never seen in training) can be unsafe while the full flip is safe
        desc = sorted(rows, key=lambda x: -x["value"])
        if desc and desc[0]["value"] == 1.0 and desc[0]["safe"]:
            lo = 1.0
            for x in desc:
                if not x["safe"]:
                    break
                lo = x["value"]
            flipped_range = [lo, 1.0]
    known = known_outcomes(task, g, gdir) | seen
    unknown = [n for n in redef if n != "return" and n not in known]
    if unknown:
        raise SystemExit(f"--redefines {unknown}: not an outcome of this task; outcomes seen: {sorted(known)} (or \"return\")")
    out = {"cand": args.cand, "op": kind, "gate": args.gate, **({"gate_unit": gate_unit} if gate_unit else {}),
           "seeds": "select",
           **({"gate_norm": gate_norm, "gate_typical_activity": gate_norm,
               "amount_units": "amounts are in the variable's units while the gate is on (amount / gate_norm x gate activity)"}
              if gate_norm is not None else {}),
           "outputs": [task.actions[o] for o in outs] if kind == "scale" else None, "curve": rows,
           "safe_range": safe_range(rows),
           **({"safe_range_flipped": flipped_range} if flipped_range and flipped_range != safe_range(rows) else {}),
           **({"redefines": redef,
                                               "redefines_note": "these outcomes / the return were not gated: the "
                                                                 "request says they change meaning (request.yaml "
                                                                 "redefines must list them)"} if redef else {}),
           "usable_for": sorted({mn for x in rows for mn in x["usable_for"]}),
           "usable_threshold": {mn: usable_threshold(mn) for mn in mem_names},
           "neighbor_tolerance": {n: {"value": v, "source": keep_tol(g, T, n)[1],
                                      "counts": {"no_decrease": "only a drop", "no_increase": "only a rise"}.get(
                                          sides.get(n), "either way")} for n, v in tol.items()},
           "unsafe_values": [x["value"] for x in rows if not x["safe"]]}
    if kind == "flip_input":
        out["value_means"] = ("how far the input is flipped: the first layer reads it as x + amount (1 - 2x); 0 = the "
                              "original network, 1 = it reads 1 - x (0 and 1 swapped)")
    if kind == "add_unit":
        out["value_means"] = ("the new unit's action amount: push = amount x coef on the raw outputs while s = 1; shift = "
                              "amount x vector in the layer's activity while s = 1 (0 = the unit changes nothing)")
    if kind == "scale" and len(us) > 1:
        sizes = {u: abs(r.stats(s, B.zero_spec(layer, [u])).get("mean_return", 0) - base["mean_return"]) for u in us}
        strongest = max(sizes, key=sizes.get)
        alone = curve([strongest])
        out["strongest_member_alone"] = {"unit": f"n{strongest}", "curve": alone, "safe_range": safe_range(alone)}
    out = B._plain(out)
    prev = card.get("sensitivity") or {}
    if prev and prev.get("op", "scale") != kind:      # keep the other kind's result: plan-check can use either
        others = dict(prev.get("other_curves") or {})
        others[prev.get("op", "scale")] = {k: prev.get(k) for k in ("safe_range", "usable_for", "gate", "gate_norm",
                                                                         "redefines", "safe_range_flipped")}
        # the curve rows, compact, so checkpoint A's reach check sees every kind of edit measured on this card
        others[prev.get("op", "scale")]["curve"] = [{k: x.get(k) for k in ("value", "safe", "member_change")}
                                                    for x in prev.get("curve") or []]
        out["other_curves"] = others
    elif prev.get("other_curves"):
        out["other_curves"] = prev["other_curves"]
    B.save_card(gdir, args.cand, "sensitivity", out, policy_hash(pol), ctx.get("version"))
    _record_cards(gdir, g)
    compact = {k: v for k, v in out.items() if k not in ("curve", "strongest_member_alone")}
    compact["curve"] = [{k: x[k] for k in ("value", "safe", "member_change", "neighbor_change", "return_frac", "usable_for")}
                        for x in out["curve"]]
    if "strongest_member_alone" in out:
        compact["strongest_member_alone_safe_range"] = out["strongest_member_alone"]["safe_range"]
    return compact


# ---------------------------------------------------------------- checkpoint A

def group_rulebook(ctx, args):
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, ["2b_subsets"], args.force_reason)
    # a group of new units only (a behavior the policy never showed) may have no localize result
    cj = cand_json(gdir) if (gdir / "candidates.json").exists() else {"members": {}, "candidates": {}}
    pol = r.base
    cs = {c["id"]: c for c in B.cards(gdir)}
    gaps = B.read_yaml(gdir / "gaps.yaml", [])
    gap_names = {x["unit"] for x in gaps}
    failure = failure_mode_ids(gaps)
    s = seeds(ctx, "val_rollouts")
    base = r.stats(s)
    nm = names(g)
    train = bank.load(ctx["run"], "train")["obs"]
    _, acts, _ = forward(pol, train)
    checks, members = {}, {}
    for m in g["members"]:
        mn, sc = m["name"], m.get("scope")
        ver = [c for c in cs.values() if (c.get("mechanism") or {}).get(mn, {}).get("verified")]
        share = {}
        for L in sorted({c["layer"] for c in ver if c.get("units")}):
            us = sorted({u for c in ver if c["layer"] == L and c.get("units") for u in c["units"]})
            st = r.many(s, [B.zero_spec(L, us, sc), B.zero_spec(L, live_units(acts, L), sc)])
            ej, el = B.effects(base, st[0], nm)[mn], B.effects(base, st[1], nm)[mn]
            share[L] = ej / el if abs(el) > 1e-9 else float("nan")
        # directions: remove (mean-ablate) every verified direction of the layer at once, in scope, vs the
        # whole layer switched off in scope
        dver = [c for c in ver if _is_direction(c)]
        for L in sorted({c["direction_layer"] for c in dver}):
            spec = []
            for c in dver:
                if c["direction_layer"] == L:
                    _, u, mu, _ = _direction(c, ctx.get("root"))
                    op = {"layer": L, "op": "remove", "vector": [float(x) for x in u], "mean": [float(x) for x in mu]}
                    if sc:
                        op["when"] = sc
                    spec.append(op)
            n_all = pol.layers[0].in_features if L == "input" else None
            whole = B.zero_spec(L, range(n_all) if L == "input" else live_units(acts, L), sc)
            st = r.many(s, [spec, whole])
            ej, el = B.effects(base, st[0], nm)[mn], B.effects(base, st[1], nm)[mn]
            share[f"{L}:directions"] = ej / el if abs(el) > 1e-9 else float("nan")
        usable = [c["id"] for c in cs.values() if mn in ((c.get("sensitivity") or {}).get("usable_for") or [])]
        extra = [c["id"] for c in cs.values() if (_is_direction(c) or _is_new_unit(c)) and mn in (c.get("mechanism") or {})]
        new_units = [c["id"] for c in cs.values() if _is_new_unit(c) and mn in (c.get("mechanism") or {})]
        extra += [c["id"] for c in cs.values() if _is_input(c) and (
            mn in ((c.get("sensitivity") or {}).get("usable_for") or []) or mn in ((c.get("coupling") or {}).get("drives") or []))]
        members[mn] = {"explained_share_verified": share, "verified": [c["id"] for c in ver], "usable_for_edits": usable,
                       "candidates": cj["members"].get(mn, {}).get("candidates", []) + extra,
                       **({"new_units": new_units} if new_units else {})}
        goal = float(m.get("goal_size", g.get("goal_size", 0.2)))
        best = _reach(cs, mn)
        members[mn]["reach"] = best
        reach_value = dict(best or {"best": "no safe dose-curve point"})
        if mn in gap_names:
            reach_value["passes_as_recorded_gap"] = bool(best is None or best["change_abs"] < goal)
        checks[f"reach:{mn}"] = B.chk(
            reach_value,
            f"a safe dose-curve point of some card moves it by >= goal {goal}"
            f" ({'absolute' if m.get('change') == 'absolute' else 'relative'} change), or a recorded gap",
            (best is not None and best["change_abs"] >= goal) or mn in gap_names)
        checks[f"editable:{mn}"] = B.chk(len(usable), ">= 1 usable candidate, or recorded as 'not editable' gap",
                                         len(usable) >= 1 or mn in gap_names)
    for cid in cj["candidates"]:
        c = cs.get(cid, {})
        checks[f"card:{cid}"] = B.chk({"mechanism": bool(c.get("mechanism")), "coupling": bool(c.get("coupling")),
                                       "sensitivity": bool(c.get("sensitivity")),
                                       **({"failure_mode": True} if cid in failure else {})},
                                      "mechanism + coupling + sensitivity, a recorded gap, or a failure-mode verdict",
                                      (c.get("mechanism") and c.get("coupling") and c.get("sensitivity")) or cid in gap_names)
    # "version" here is the run's active version id (v-..., armedit.versions: base + enabled edit layers) the
    # rulebook was measured on. It is not final_eval.version (written by group_final_eval below): that one is the
    # *group* version (policy hash + group.yaml hash), the key of status.yaml final_evals.
    book = {"group": g["name"], "weights": policy_hash(pol), "version": ctx.get("version"), "members": {}, "subsets": B.read_yaml(gdir / "subsets.yaml", {}),
            "gaps": [x for x in gaps if x.get("kind") != "failure_mode"],
            # units whose switch-off moves a member only by breaking the task: failure modes, not edit handles
            "failure_modes": [x for x in gaps if x.get("kind") == "failure_mode"]}
    for mn, v in members.items():
        rows = []
        for cid in v["candidates"]:
            c = cs.get(cid, {})
            mech = (c.get("mechanism") or {}).get(mn, {})
            rows.append({"id": cid, "kind": c.get("kind"), "verified": bool(mech.get("verified")),
                         "fires_when": mech.get("fires_when"), "matters_when": mech.get("matters_when"),
                         "type": mech.get("type"), "meaning": mech.get("meaning"),
                         "direction": {k: c.get(k) for k in ("direction_layer", "variable", "scope")} if _is_direction(c) else None,
                         "new_unit": ({"layer": c.get("layer"), "intended": c.get("intended"),
                                       "action": next(iter((c.get("op") or {}).get("action") or {}), None),
                                       "default_amount": (c.get("op") or {}).get("amount"),
                                       "design_val": {k: ((mech.get("checks") or {}).get("val") or {}).get(k)
                                                      for k in ("mcc", "off_target", "on_target", "share_on")},
                                       "explained_share": "n/a: a new behavior, not part of what the network computed"}
                                      if _is_new_unit(c) else None),
                         **({"input": c.get("input")} if _is_input(c) else {}),
                         "edit": (c.get("sensitivity") or {}).get("op"), "gate": (c.get("sensitivity") or {}).get("gate"),
                         "push": (mech.get("checks") or {}).get("push"),
                         "tags": (c.get("coupling") or {}).get("tags"),
                         "safe_range": (c.get("sensitivity") or {}).get("safe_range"),
                         "usable": cid in v["usable_for_edits"], "held_out": c.get("held_out", {}).get(mn),
                         **({"verdict": "failure_mode"} if cid in failure else {})})
        # reach: the best safe dose-curve point overall and in each direction (request-check reads it)
        book["members"][mn] = {"explained_share_verified": v["explained_share_verified"], "candidates": rows,
                               "reach": B._plain(v["reach"])}
    B.write_yaml(gdir / "rulebook.yaml", book)
    passed = all(c["ok"] for c in checks.values())
    fails = [k for k, c in checks.items() if not c["ok"]]
    if passed:
        nxt = f"final-eval --group {g['name']} (once; do not revise cards after)"
    else:
        h = []
        if any(f.startswith("reach") for f in fails):
            h.append("no card reaches the goal size safely: widen a dose curve (sensitivity --grid), try another kind of "
                     "edit or a direction card (probe --save), one more localize round; else `gap` the member "
                     "('understood, can't be moved that far safely')")
        if any(f.startswith("editable") for f in fails):
            h.append("no usable candidate: dose curves for more candidates, or a gap")
        if any(f.startswith("card") for f in fails):
            h.append("finish the missing card sections (mechanism / coupling / sensitivity) or record gaps")
        nxt = "; ".join(h)
    info = {"explained_share_verified": {mn: B._plain(v["explained_share_verified"]) for mn, v in members.items()},
            "note": "verified cards' joint effect / whole layer off (both in scope); information only, not a gate"}
    B.record(gdir, "A_rulebook", passed, checks, nxt, {"info": info})
    return {"passed": passed, "failed": fails, "checks": checks, "members": B._plain(members), "info": info,
            "rulebook": str(gdir / "rulebook.yaml"), "next": nxt}


def _reach(cs, mn):
    """The largest |change| of member `mn` at a SAFE point of any card's dose curve (every kind of edit
    measured on the card: the current curve and the compact curves kept in other_curves), with the best safe point
    in each direction: `increase` (largest positive change) and `decrease` (largest negative change), None where
    no safe point moves it that way. None when no safe point moves it at all."""
    best, by_dir = None, {"increase": None, "decrease": None}
    for c in cs.values():
        sens = c.get("sensitivity") or {}
        curves = [(sens.get("op", "scale"), sens.get("gate"), sens.get("curve") or [], sens.get("redefines"))]
        curves += [(op, oc.get("gate"), oc.get("curve") or [], oc.get("redefines"))
                   for op, oc in (sens.get("other_curves") or {}).items()]
        for op, gate, rows, redef in curves:
            for x in rows:
                v = (x.get("member_change") or {}).get(mn)
                if not x.get("safe") or v is None or not np.isfinite(v):
                    continue
                point = {"card": c["id"], "op": op, "gate": gate, "dose": x.get("value"), "change": v,
                         **({"safe_with_redefines": redef} if redef else {})}
                if best is None or abs(v) > best["change_abs"]:
                    best = {**point, "change_abs": abs(v)}
                d = "increase" if v > 0 else "decrease" if v < 0 else None
                if d and (by_dir[d] is None or abs(v) > abs(by_dir[d]["change"])):
                    by_dir[d] = point
    return None if best is None else {**best, **by_dir}


def reach_in_direction(reach, direction):
    """The rulebook's safe reach of a member in `direction` (a signed change, or None). A reach recorded before the
    per-direction fields (older rulebooks) holds only the overall best `change`: it counts for its own sign only."""
    if not reach:
        return None
    if "increase" in reach or "decrease" in reach:
        p = reach.get(direction)
        return None if not p else p.get("change")
    v = reach.get("change")
    if v is None:
        return None
    return v if (v > 0) == (direction == "increase") and v != 0 else None


def rulebook_reach(gdir):
    """{member: reach} from rulebook.yaml (members.<m>.reach); a rulebook written before that field falls back to
    the A_rulebook checkpoint's `reach:<m>` values in status.yaml."""
    book = B.read_yaml(gdir / "rulebook.yaml", {}) or {}
    out = {m: v["reach"] for m, v in (book.get("members") or {}).items() if isinstance(v, dict) and "reach" in v}
    st = (B.status(gdir).get("checkpoints") or {}).get("A_rulebook") or {}
    for k, c in (st.get("checks") or {}).items():
        if k.startswith("reach:") and k[len("reach:"):] not in out and isinstance(c, dict):
            v = c.get("value")
            out[k[len("reach:"):]] = v if isinstance(v, dict) and "change" in v else None
    return out


NO_REACH = "none in the requested direction"


def reach_request_check(reach, direction, size, tol, gap):
    """request-check `reach:<member>`: the rulebook reaches >= (1 - tol) x size safely in the requested direction.
    A recorded gap does not excuse it: the gap says the rulebook already knows the change can't be reached safely,
    so the user is told (or the request shrunk) before any plan is written."""
    other = "decrease" if direction == "increase" else "increase"
    want, opp = reach_in_direction(reach, direction), reach_in_direction(reach, other)
    need_size = round((1 - tol) * size, 6)
    ok = want is not None and abs(want) >= need_size
    value = {"direction": direction, "requested_size": size, "tolerance": tol,
             f"reachable_{direction}": want, f"reachable_{other}": opp,
             "source": ("rulebook per-direction reach" if reach and ("increase" in reach or "decrease" in reach)
                        else "rulebook overall best change (older rulebook: its sign only)" if reach
                        else "no safe dose-curve point"),
             **({"recorded_gap": True} if gap else {})}
    need = f"a safe dose-curve point moves it {direction} by >= (1 - {tol}) x {size} = {need_size}"
    if not ok:
        need += (f"; reachable safely: {direction} {want if want is not None else 'none'}, "
                 f"{other} {opp if opp is not None else 'none'}")
        if gap:
            need += (f"; recorded as a gap: the largest safe change is "
                     f"{want if want is not None else NO_REACH}: tell the user, or shrink the request")
    return B.chk(value, need, ok)


NOT_RECORDED = "not recorded (the rulebook predates per-direction reach: re-run group-rulebook)"


def goal_check(pred, direction, size, tol, largest=None, recorded=True):
    """plan-check `goal:<member>`: the prediction is in the requested direction and >= (1 - tol) x size. `largest`
    is the rulebook's safe reach in the requested direction (None: there is none)."""
    need_size = round((1 - tol) * size, 6)
    ok = pred is not None and goal_met(float(pred), direction, size, tol)
    need = f"predicted {direction} by >= (1 - {tol}) x {size} = {need_size}"
    if not ok:
        need += (f"; the plan can't reach the goal: re-plan from the dose curves, or tell the user the largest safe "
                 f"change ({largest if largest is not None else NO_REACH if recorded else NOT_RECORDED})")
    return B.chk({"prediction": pred, "direction": direction, "requested_size": size, "tolerance": tol,
                  "largest_safe_change": largest if largest is not None else NO_REACH if recorded else NOT_RECORDED},
                 need, ok)


def group_final_eval(ctx, args):
    gdir, g, r = open_group(ctx, args.group, ["A_rulebook"], args.force_reason)
    st = B.status(gdir)
    import hashlib
    version = f"{policy_hash(r.base)}:{hashlib.sha1((gdir / 'group.yaml').read_bytes()).hexdigest()[:8]}"
    prev = (st.get("final_evals") or {}).get(version)
    # the ledger (status.yaml final_evals[version]): every "<card>:<member>" evaluated for this version and the hash
    # of what was evaluated. After a final-eval of this version only pairs not in it are evaluated: each card gets
    # exactly one held-out evaluation, and the ones already evaluated are never re-run (even when the card file was
    # deleted and re-made, or changed since: that is reported, the result stands for the earlier version)
    cards = B.cards(gdir)
    if prev is not None and "evaluated" not in prev:      # a ledger written before the list: the cards' held_out
        prev = {**prev, "evaluated": sorted(f"{c['id']}:{mn}" for c in cards for mn in (c.get("held_out") or {}))}
    done = set((prev or {}).get("evaluated") or [])
    hashes = dict((prev or {}).get("hashes") or {})
    changed = [{"cand": c["id"], "member": mn, "note": CHANGED_AFTER_HELD_OUT}
               for c in cards for mn, mech in (c.get("mechanism") or {}).items()
               if f"{c['id']}:{mn}" in done and f"{c['id']}:{mn}" in hashes
               and hashes[f"{c['id']}:{mn}"] != _held_out_hash(c, mn, ctx.get("root"))]
    todo = [(c, mn, mech) for c in cards for mn, mech in (c.get("mechanism") or {}).items()
            if mech.get("verified") and f"{c['id']}:{mn}" not in done]
    if prev is not None and not todo:
        raise SystemExit(json.dumps({"refused": True, "why": "final-eval already ran for this group version and every "
                                     "verified card has its held-out result; the held-out result stands. Extend the "
                                     "group to make a new version.",
                                     **({"changed_after_held_out": changed} if changed else {})}))
    rows = []
    for c, mn, mech in todo:
        if _is_new_unit(c):
            test, failed = _unit_design(ctx, r.base, gdir, c["op"], c.get("intended") or mech.get("intended"),
                                        "test", allow_test=True)
            keys = ("mcc", "off_target", "on_target", "share_on", "states")
            nums = {"passed": not failed, "failed": failed, "test": B._plain({k: test[k] for k in keys}),
                    "val": {k: ((mech.get("checks") or {}).get("val") or {}).get(k) for k in keys},
                    "how": "the design check (detector vs the intended condition) on the test states; no rollouts"}
            card = B.load_card(gdir, c["id"])
            card.setdefault("held_out", {})[mn] = {**nums, "card_hash": _held_out_hash(c, mn, ctx.get("root"))}
            B.write_yaml(B.card_path(gdir, c["id"]), card)
            rows.append({"cand": c["id"], "member": mn, **nums})
            continue
        if _is_direction(c):
            nums = _direction_held_out(ctx, r.base, c, mech)
            card = B.load_card(gdir, c["id"])
            card.setdefault("held_out", {})[mn] = {**nums, "card_hash": _held_out_hash(c, mn, ctx.get("root"))}
            B.write_yaml(B.card_path(gdir, c["id"]), card)
            rows.append({"cand": c["id"], "member": mn, **nums})
            continue
        ns = type("A", (), {})()
        ns.group, ns.member, ns.unit, ns.cand = g["name"], mn, c["id"], c["id"]
        ns.meaning = mech.get("meaning")
        if c["kind"] == "single":
            ns.tonic = mech["kind"] == "tonic"
            ns.strength, ns.fires_when = mech.get("strength"), None if ns.tonic else mech.get("fires_when")
            ns.matters_when, ns.threshold = mech.get("matters_when"), mech.get("fire_threshold")
            res = check_mechanism(ctx, ns, test=True)
        else:
            ns.fires_when = mech.get("fires_when")
            res = set_type(ctx, ns, test=True)
        card = B.load_card(gdir, c["id"])
        nums = _held_out_numbers(res, mech.get("checks") or {})
        card.setdefault("held_out", {})[mn] = {**nums, "card_hash": _held_out_hash(c, mn, ctx.get("root"))}
        B.write_yaml(B.card_path(gdir, c["id"]), card)
        rows.append({"cand": c["id"], "member": mn, **nums})
    st = B.status(gdir)
    n_pass, n_of = sum(x["passed"] for x in rows), len(rows)
    new = [f"{c['id']}:{mn}" for c, mn, _ in todo]
    new_hashes = {f"{c['id']}:{mn}": _held_out_hash(c, mn, ctx.get("root")) for c, mn, _ in todo}
    if prev is None:
        st.setdefault("final_evals", {})[version] = {"passed": n_pass, "of": n_of, "evaluated": new,
                                                     "hashes": new_hashes}
    else:            # cards added after this version's final-eval: added to its totals, listed as later
        st["final_evals"][version] = {**prev, "passed": prev["passed"] + n_pass, "of": prev["of"] + n_of,
                                      "evaluated": list(prev["evaluated"]) + new,
                                      "hashes": {**(prev.get("hashes") or {}), **new_hashes},
                                      "later": list(prev.get("later") or []) + [
                                          {"cards": sorted({x["cand"] for x in rows}), "passed": n_pass, "of": n_of}]}
    B.write_yaml(gdir / "status.yaml", st)
    tot = st["final_evals"][version]
    book = B.read_yaml(gdir / "rulebook.yaml")
    if book:            # the rulebook was written before final-eval: fill in the held-out results
        for mn, mv in (book.get("members") or {}).items():
            for row in mv.get("candidates", []):
                card = B.load_card(gdir, row["id"]) or {}
                row["held_out"] = (card.get("held_out") or {}).get(mn)
        book["final_eval"] = {"version": version, "passed": tot["passed"], "of": tot["of"]}
        B.write_yaml(gdir / "rulebook.yaml", book)
    B.decision(gdir, f"final-eval ran for group version {version}: {n_pass}/{n_of} held out"
               + (f" (cards with no held-out result yet: {sorted({x['cand'] for x in rows})}; this version now "
                  f"{tot['passed']}/{tot['of']})" if prev is not None else ""))
    return {"version": version, "passed": sum(x["passed"] for x in rows), "of": len(rows), "rows": rows,
            "version_total": {"passed": tot["passed"], "of": tot["of"]},
            **({"changed_after_held_out": changed} if changed else {}),
            "next": "report these as they are; edits: write edits/<name>/request.yaml, then request-check"}


CHANGED_AFTER_HELD_OUT = "changed after held-out; result stands for the earlier version"


def _held_out_hash(card, mn, base=None):
    """A hash of what a held-out result was computed from: the member's mechanism and the card's op / units /
    direction (not its held_out, coupling or sensitivity sections). A direction card's direction file counts by its
    contents too (a re-probe written to the same path is a change); a missing file hashes as None."""
    keep = {k: card.get(k) for k in ("kind", "layer", "units", "op", "intended", "input", "direction_layer",
                                    "direction_file", "variable", "scope", "keep_fixed", "zero_units")}
    keep["mechanism"] = (card.get("mechanism") or {}).get(mn)
    if card.get("direction_file"):
        import hashlib
        f = edit.at_base(card["direction_file"], base)
        keep["direction_file_sha1"] = hashlib.sha1(f.read_bytes()).hexdigest() if f.is_file() else None
    return _op_hash(keep)


def _direction_held_out(ctx, pol, card, mech):
    """A direction card's held-out check: the same probe (fit on train, frozen settings) scored on the test
    states: is the variable still readable from the layer, and is the direction still used beyond random?"""
    spec = json.loads(edit.at_base(card["direction_file"], ctx.get("root")).read_text())
    task = ctx["task"]
    res = analysis.probe(pol, bank.load(ctx["run"], "train")["obs"], bank.load(ctx["run"], "test", allow_test=True)["obs"],
                         task.variables, card["direction_layer"], card["variable"], scope=card.get("scope"),
                         min_r2=spec.get("min_r2", 0.9), keep_fixed=spec.get("keep_fixed"), inputs=list(task.inputs))
    keys = ("probe", "metric", "remove_direction_score", "remove_random_direction_score", "used_beyond_random", "null_kind")
    test = {k: res[k] for k in keys}
    failed = [] if res["used_beyond_random"] else ["used_beyond_random"]
    return {"passed": not failed, "failed": failed, "test": B._plain(test),
            "val": {k: (mech.get("checks") or {}).get(k) for k in keys}}


def _held_out_numbers(test, val):
    """The numbers behind a held-out pass/fail, next to the validation numbers they're compared with."""
    def pick(r):
        b, a, c, rep = r.get("behavioral") or {}, r.get("activation") or {}, r.get("condition") or {}, r.get("replacement") or {}
        out = {"effect_off": b.get("effect_off_everywhere", r.get("joint_effect")), "p": b.get("p"),
               "mcc": a.get("mcc"), "true_share": c.get("true_share"), "false_share": c.get("false_share"),
               "recovery": rep.get("recovery"), "type": r.get("type")}
        return {k: v for k, v in out.items() if v is not None}
    return {"passed": test["passed"], "failed": test["failed"], "test": pick(test), "val": pick(val)}


# ---------------------------------------------------------------- step 6

def request_redefines(req):
    """request.yaml `redefines`: outcome names (and/or "return") the request itself says change meaning."""
    raw = (req or {}).get("redefines") or []
    return [str(x) for x in raw] if isinstance(raw, list) else []


def _parse_redefines(s):
    return [x.strip() for x in str(s).split(",") if x.strip()] if s else []


def known_outcomes(task, g, gdir, base=None):
    """Outcome names this task can end with: the adapter's OUTCOMES when it lists them; else every outcome seen in
    `base` stats, named by a group metric ("outcome: X"), or seen in a card's dose curve."""
    listed = getattr(getattr(task, "mod", None), "OUTCOMES", None)
    if listed:
        return set(map(str, listed))
    out = B.outcome_names(base or {})
    for b in (g or {}).get("members", []) + (g or {}).get("neighbors", []):
        m = str(b.get("metric", ""))
        if m.startswith("outcome:"):
            out.add(m.split(":", 1)[1].strip())
    for c in B.cards(gdir) if (gdir / "cards").exists() else []:
        for x in (c.get("sensitivity") or {}).get("curve") or []:
            out |= set((x.get("bad_outcomes") or {}).keys())
    return out


def edit_safety_checks(base, new, T, redefines):
    """edit-check's safety gate: `safe` (return and bad outcomes, skipping exactly the redefined names) and one
    `redefined:<name>` check per redefined name (information: its change; always ok)."""
    redef = list(redefines or [])
    checks = {"safe": B.chk({"return_frac": new["mean_return"] / base["mean_return"] if base["mean_return"] else float("nan"),
                             "bad_outcomes": B.outcome_changes(base, new), **({"redefines": redef} if redef else {})},
                            f"return >= {T['edit_return_frac']}, bad outcomes up <= {T['edit_max_outcome_rise']}"
                            + (f" (not gated, redefined by the request: {redef})" if redef else ""),
                            B.safe(new, base, T, redefines=redef))}
    for n, v in B.redefined_values(base, new, redef).items():
        checks[f"redefined:{n}"] = B.chk(v, "information: redefined by the request (request.yaml redefines), not gated", True)
    return checks


def request_check(ctx, args):
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, ["A_rulebook"], args.force_reason)
    d = gdir / "edits" / args.name
    req = B.read_yaml(d / "request.yaml")
    if not req:
        raise SystemExit(f"write {d / 'request.yaml'} first: request, change [{{member, direction, size}}], keep [names]")
    nm = names(g)
    mem_names = [m["name"] for m in g["members"]]
    checks = {}
    for c in req.get("change", []):
        checks[f"change:{c.get('member')}"] = B.chk(c.get("member"), f"a member of {g['name']}", c.get("member") in mem_names)
        checks[f"direction:{c.get('member')}"] = B.chk(c.get("direction"), "increase|decrease",
                                                       c.get("direction") in ("increase", "decrease"))
    for k in req.get("keep", []):
        checks[f"keep:{k}"] = B.chk(k, "a member or neighbor", k in nm or k == "return")
    if not req.get("change"):
        checks["change"] = B.chk(None, "at least one change", False)
    # the rulebook can move each requested member that far safely in the requested direction (the same tolerance
    # edit-check uses for the goal); a recorded gap does not excuse it (the gap says it can't be reached safely)
    reach = rulebook_reach(gdir)
    gap_names = {x.get("unit") for x in B.read_yaml(gdir / "gaps.yaml", []) or [] if isinstance(x, dict)}
    for c in req.get("change", []):
        mn = c.get("member")
        if mn in mem_names and c.get("direction") in ("increase", "decrease"):
            checks[f"reach:{mn}"] = reach_request_check(reach.get(mn), c["direction"], float(c.get("size", 0.2)),
                                                        T["goal_tolerance"], mn in gap_names)
    base = r.stats(seeds(ctx, "val_rollouts"))
    known = known_outcomes(ctx["task"], g, gdir, base)
    raw = req.get("redefines")
    if raw is not None and not (isinstance(raw, list) and all(isinstance(x, str) for x in raw)):
        checks["redefines"] = B.chk(raw, "a list of outcome names and/or \"return\"", False)
    for n in (raw if isinstance(raw, list) else []):
        n = str(n)
        in_keep = n in (req.get("keep") or [])
        checks[f"redefines:{n}"] = B.chk(
            {"name": n, "also_in_keep": in_keep, "known": n == "return" or n in known},
            f"\"return\" or a known outcome ({sorted(known)}), not also in keep (a redefined outcome changes on purpose)",
            (n == "return" or n in known) and not in_keep)
    passed = all(c["ok"] for c in checks.values())
    fails = [k for k, c in checks.items() if not c["ok"]]
    nxt = (f"write edits/{args.name}/plan.yaml (ops, cards, prediction) from the cards' dose curves, then plan-check"
           if passed else "a behavior the group lacks: extend group.yaml (back to step 1; cached results are reused) "
                          "or define a new group")
    short = [f for f in fails if f.startswith("reach:")]
    if short:
        why = "; ".join(f"{f[len('reach:'):]}: {checks[f]['need'].split('; ', 1)[-1]}" for f in short)
        nxt = (f"no card reaches the request safely in the requested direction ({why}): widen a dose curve or find "
               f"another card (back to step 5 / checkpoint A), or tell the user the largest safe change, or shrink the request"
               + ("; " + nxt if len(short) < len(fails) else ""))
    B.record(gdir, "6_request", passed, checks, nxt, {"edit": args.name})
    return {"passed": passed, "failed": fails, "checks": checks, "reach_note": REACH_NOTE,
            "baseline": {n: base.get(f"beh_{n}") for n in nm}, "next": nxt}


REACH_NOTE = "reach is per member; reaching several members together is checked at plan-check"


# ---------------------------------------------------------------- step 7

def _in_range(card, op):
    """The op's size must lie inside the safe range measured for the same kind of edit on that card."""
    sens = card.get("sensitivity") or {}
    curves = {sens.get("op", "scale"): sens, **(sens.get("other_curves") or {})}
    kind = "scale" if op["op"].startswith("scale") else op["op"]
    c = curves.get(kind)
    if not c or not c.get("safe_range"):
        return False, f"no {kind} dose curve on this card"
    sr = c["safe_range"]
    if kind == "flip_input" and c.get("safe_range_flipped"):
        # a flip is safe near 0 (barely flipped) and/or near 1 (fully flipped); in between the input reads ~0.5,
        # which the network never saw: accept an amount inside either safe interval
        v = float(op.get("amount", 1.0))
        srf = c["safe_range_flipped"]
        return (sr[0] <= v <= sr[1]) or (srf[0] <= v <= srf[1]), {"safe_range": sr, "safe_range_flipped": srf}
    if kind == "shift" and (c.get("gate") is not None) != (op.get("gate") is not None):
        return False, f"dose curve gate {c.get('gate')!r} differs from the op's gate"
    v = op.get(VALUE_KEY[op["op"]], 1.0)
    if kind == "shift" and op.get("gate") is not None:
        # compare effective shifts: the op's amount / its gate_norm, in the curve's units (x the curve's gate_norm)
        g_op, g_card = float(op.get("gate_norm") or 1.0), float(c.get("gate_norm") or 1.0)
        if g_op != g_card:
            v_card = v / g_op * g_card
            return sr[0] <= v_card <= sr[1], {"safe_range": sr, "curve_gate_norm": g_card, "op_gate_norm": g_op,
                                              "op_amount_in_curve_units": v_card}
    return sr[0] <= v <= sr[1], sr


def _curve_redefines(card, op):
    """(redefines, the curve row at the op's value or None) of the dose curve for the op's kind of edit on the card."""
    sens = card.get("sensitivity") or {}
    kind = "scale" if op["op"].startswith("scale") else op["op"]
    if sens.get("op", "scale") == kind:
        c = sens
    else:
        c = (sens.get("other_curves") or {}).get(kind) or {}
    v = op.get(VALUE_KEY.get(op["op"], "amount"), 1.0)
    rows = [x for x in c.get("curve") or [] if x.get("value") is not None]
    row = min(rows, key=lambda x: abs(float(x["value"]) - float(v))) if rows else None
    return list(c.get("redefines") or []), row


def _unit_op_ok(task, card, op, base=None):
    """An add_unit op in a plan: the same detector and action as its card (design-unit checked that one), and an
    amount inside the card's add_unit safe range. Amount 0 (a pure detector that other units read) is always in."""
    def same(o):
        return {k: o.get(k) for k in ("layer", "name", "detector", "action")}
    if not card.get("op"):
        return False, "the card has no add_unit op (design-unit --save)"
    want = resolve_add_unit(task, {**card["op"], "op": "add_unit", "name": card["id"][2:]}, base)
    if json.dumps(same(want), sort_keys=True) != json.dumps(same(op), sort_keys=True):
        return False, "the op's layer/name/detector/action differ from the card's op (the one design-unit checked)"
    if float(op.get("amount", 1.0)) == 0.0:
        return True, "amount 0: a pure detector (changes nothing by itself)"
    return _in_range(card, op)


def _owner(op, plan, cs):
    if op.get("card"):
        return op["card"] if op["card"] in cs else None
    if op.get("op") == "flip_input":
        hit = [cid for cid in plan.get("cards", []) if _is_input(cs.get(cid)) and cs[cid].get("input_index") == op.get("input")]
        return hit[0] if hit else None
    hit = [cid for cid in plan.get("cards", []) if cid in cs and cs[cid].get("layer") == op.get("layer")
           and op.get("unit") in (cs[cid].get("units") or [])]
    return hit[0] if hit else None


def plan_check(ctx, args):
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, ["6_request"], args.force_reason)
    d = gdir / "edits" / args.name
    req, plan = B.read_yaml(d / "request.yaml"), B.read_yaml(d / "plan.yaml")
    if not plan:
        raise SystemExit(f"write {d / 'plan.yaml'}: ops, cards (ids the ops come from), prediction {{name: rel change}}")
    ops = resolve_ops(task, plan["ops"], ctx["run"], ctx.get("root"))
    cs = {c["id"]: c for c in B.cards(gdir)}
    redef = request_redefines(req)
    checks = {}
    by_card = {}
    owners = {}
    for i, o in enumerate(ops):
        owner = _owner(o, plan, cs)
        owners[id(o)] = owner
        label = f"op{i}:{o['op']}:{o.get('card') or o['layer'] + '.n' + str(o.get('unit'))}"
        if not owner:
            checks[label] = B.chk(None, "comes from a card (plan.cards, or the op's `card` field for shift, add_unit and "
                                        "flip_input ops)", False)
            continue
        if o["op"] == "add_unit":
            ok, sr = _unit_op_ok(task, cs[owner], o, ctx.get("root"))
        else:
            ok, sr = _in_range(cs[owner], o)
        v = o.get(VALUE_KEY[o["op"]], 1.0)
        checks[label] = B.chk(sr, f"{VALUE_KEY[o['op']]} {v} inside the card's safe range for this kind of edit", ok)
        by_card.setdefault(owner, []).append(o)
        c_redef, c_row = _curve_redefines(cs[owner], o)
        if c_redef:
            extra = sorted(set(c_redef) - set(redef))
            checks[f"{label}:redefines"] = B.chk(
                {"dose_curve_redefines": c_redef, "request_redefines": redef, "not_in_request": extra},
                "the dose curve's safe range skipped only outcomes the request redefines (request.yaml redefines)",
                not extra)
        for n in redef:
            if c_row is not None and f"redefined:{n}" not in checks:
                val = ({"return_frac": c_row.get("return_frac")} if n == "return"
                       else (c_row.get("bad_outcomes") or {}).get(n) or {"change": 0.0})
                checks[f"redefined:{n}"] = B.chk({"card": owner, "dose": c_row.get("value"), **val},
                                                 "information: redefined by the request, not gated (dose curve, select "
                                                 "episodes)", True)
    # a shift gated by U.<name> runs with that unit's add_unit op (from the plan, else its card; at amount 0 where the
    # unit's own op is not part of the run)
    full = with_gate_units(gdir, task, r.base, ops, ops, ctx.get("root"))
    runs = {cid: with_gate_units(gdir, task, r.base, cops, ops, ctx.get("root")) for cid, cops in by_card.items()}
    size, size_ok = plan_size(r.base, full, cs, by_card)
    checks["size"] = B.chk(size, "<= 5 scaled/biased units (more only for one coupled set); shift, add_unit and "
                                 "flip_input ops touch no hidden unit's own weights and are not limited by the 5-unit "
                                 "rule (their size is checked against the card's safe range)",
                           size_ok)
    pred = dict(plan.get("prediction") or {})
    changed = [c["member"] for c in req.get("change", [])]
    checks["prediction"] = B.chk(pred, "a predicted change for every requested member, written before running",
                                 all(mn in pred for mn in changed))
    nm = names(g)
    corrected = {}
    if len(by_card) > 1:
        s = seeds(ctx, "select")
        base = r.stats(s)
        sts = r.many_edits(s, list(runs.values()) + [full])
        singles, comb = [B.effects(base, x, nm) for x in sts[:-1]], B.effects(base, sts[-1], nm)
        dirs = {c["member"]: c.get("direction") for c in req.get("change", [])}
        for mn in changed:
            summed = float(np.nansum([x[mn] for x in singles]))
            ok, record_comb, short = additivity(comb[mn], summed, dirs.get(mn), T["additivity_tol"])
            checks[f"additive:{mn}"] = B.chk({"combined": comb[mn], "sum_of_singles": summed, "shortfall": short},
                                             f"not short of the sum (in the requested direction) by more than "
                                             f"{T['additivity_tol']:.0%}, same sign; overshooting passes", ok)
            if record_comb:
                pred[f"{mn}__from_combined_run"] = comb[mn]
                corrected[mn] = comb[mn]
    # shifts gated by different units: a shift must not move another gate (its edit would leak into that gate's
    # situation and the result would depend on op order)
    xt = gate_crosstalk(task, r.base, full, lambda: bank.load(ctx["run"], "train")["obs"],
                        lambda o: owners.get(id(o)), float(T.get("gate_crosstalk_max", 0.05)))
    checks.update(xt)
    checks["order_independent"] = order_independent(r.base, full, float(T.get("order_rel_tol", 1e-6)))
    # the prediction (the corrected one where the combined run was recorded) reaches the goal: the same direction
    # and tolerance edit-check uses
    reach = rulebook_reach(gdir)
    for c in req.get("change", []):
        mn = c["member"]
        p = corrected[mn] if mn in corrected else (plan.get("prediction") or {}).get(mn)
        checks[f"goal:{mn}"] = goal_check(p, c.get("direction"), float(c.get("size", 0.2)), T["goal_tolerance"],
                                          reach_in_direction(reach.get(mn), c.get("direction")),
                                          recorded=mn in reach)
    # the plan-check record: the prediction as written, and the corrected one (the combined run) where the singles
    # didn't add up; edit-check compares with the corrected prediction while plan.yaml is unchanged
    pc = {"plan_sha1": _plan_sha1(d), "prediction": plan.get("prediction") or {}, "corrected": corrected,
          "why_corrected": ("the combined edit was off the sum of the single cards' edits by more than additivity_tol "
                            "(select episodes): the combined run's change is the prediction to check against")
          if corrected else None,
          "additivity": {k[len("additive:"):]: v["value"] for k, v in checks.items() if k.startswith("additive:")}}
    B.write_yaml(d / "plan_check.yaml", pc)
    if args.approved_by:
        if args.approved_by == "assumed":
            B.decision(gdir, f"edit plan {args.name} not approved by the user (unattended run); assumed")
        checks["user_approved"] = B.chk(args.approved_by, "user or assumed", True)
    else:
        checks["user_approved"] = B.chk(None, "show plan.yaml and the prediction to the user; re-run with --approved-by user", False)
    passed = all(c["ok"] for c in checks.values())
    fails = [k for k, c in checks.items() if not c["ok"]]
    nxt = (f"edit-check --group {g['name']} --name {args.name}" if passed else
           "outside a safe range or not additive: re-plan from the dose curves, or go back to sensitivity; "
           "if nothing reaches the goal safely, tell the user the largest safe change")
    leaks = [checks[f]["value"]["why"] for f in fails if f.startswith("gate_crosstalk:")]
    if leaks:
        nxt = "; ".join(leaks) + "; also " + nxt
    if not passed and any(f.startswith("goal:") for f in fails):
        nxt = ("the plan can't reach the goal: re-plan from the dose curves, or tell the user the largest safe change ("
               + ", ".join(f"{f[len('goal:'):]}: {checks[f]['value']['largest_safe_change']}"
                           for f in fails if f.startswith("goal:")) + ")"
               + ("; also " + nxt if any(not f.startswith("goal:") and f != "user_approved" for f in fails) else ""))
    B.record(gdir, "7_plan", passed, checks, nxt, {"edit": args.name})
    return {"passed": passed, "failed": fails, "checks": checks, "next": nxt,
            **({"corrected_prediction": corrected} if corrected else {}), "plan_check_record": str(d / "plan_check.yaml")}


def _gate_name(task, layer, key):
    if isinstance(key, str):
        return key
    return _input_name(task, key) if layer == "input" else f"n{key}"


def gate_crosstalk(task, pol, ops, load_train, owner_of, limit):
    """plan-check `gate_crosstalk:<card>` for every shift gated by a unit g when the plan's shifts use other gates
    too: for each other gate h of the same layer, the shift that h's reader sees while g is on, |the shift vector's
    component on h x the op's effective amount (amount / gate_norm) x g's typical on-activity|, divided by h's typical
    on-activity, must be <= `limit` (gate_crosstalk_max). With gate_norm = g's typical on-activity (as sensitivity sets
    it) that is |component x amount| / h's typical on-activity. Typical on-activity: the train states, the same number
    as sensitivity's gate_norm. {} when the plan has fewer than two gates.
    Not covered (left as they are): an ungated shift whose vector has a component on a gate column, and a shift
    whose vector has a component on its own gate (g = h); both also make the result depend on op order, which
    order_independent records."""
    shifts = [o for o in ops if o.get("op") == "shift" and o.get("gate") is not None]
    gates = []
    for o in shifts:
        if (o["layer"], o["gate"]) not in gates:
            gates.append((o["layer"], o["gate"]))
    if len(gates) < 2:
        return {}
    train = load_train()
    # every added unit present (amount 0: only detectors), so U.<name> gates resolve and vectors are padded
    edited = edit.apply(pol, [{**o, "amount": 0.0} for o in ops if o.get("op") == "add_unit"])[0]
    acts = {}

    def typical(layer, key):
        if isinstance(key, str):
            if "U" not in acts:
                acts["U"] = forward(edited, train)[1]
            return gate_typical_activity(edit.unit_activity(edited, acts["U"], key))
        if layer == "input":
            return gate_typical_activity(train[:, key])
        if "base" not in acts:
            acts["base"] = forward(pol, train)[1]
        return gate_typical_activity(acts["base"][layer][:, key])
    typ = {gk: typical(*gk) for gk in gates}
    out = {}
    for i, o in enumerate(shifts):
        L, g = o["layer"], o["gate"]
        v = edit.dense_vector(edited, o)
        eff = edit.effective_amount(o)
        rows = out.setdefault(f"gate_crosstalk:{o.get('card') or owner_of(o) or f'{L}.gate.{g}'}", {})
        for (Lh, h) in gates:
            if Lh != L or h == g:
                continue
            comp = float(sum(sg * v[j] for j, sg in edit.ref(edited, L, h)))
            ratio = abs(comp * eff * typ[(L, g)]) / typ[(Lh, h)]
            name = _gate_name(task, L, h)
            if name not in rows or ratio > rows[name]["ratio"]:
                rows[name] = {"component": comp, "effective_amount": eff, "gate_typical_on_activity": typ[(L, g)],
                              "typical_on_activity": typ[(Lh, h)], "ratio": ratio}
    checks = {}
    for label, rows in out.items():
        bad = {n: x for n, x in rows.items() if not x["ratio"] <= limit}
        value = {**rows, "max": max((x["ratio"] for x in rows.values()), default=0.0)}
        if bad:
            zero = [n for n in bad if not n.startswith("U.")]
            value["why"] = "; ".join(
                f"the shift moves the other gate {n} (component {x['component']:.4g} x effective amount "
                f"{x['effective_amount']:.4g} x the gate's own on-activity {x['gate_typical_on_activity']:.4g} / "
                f"{n}'s typical on-activity {x['typical_on_activity']:.4g} = "
                f"{x['ratio']:.4g} > gate_crosstalk_max {limit})" for n, x in bad.items()) + (
                f": its edit leaks into {', '.join(bad)}'s situation and the result depends on op order; zero those "
                f"units in the direction (`probe ... --zero-units {','.join(zero) if zero else 'nH,...'}`) or gate on "
                f"dedicated detector units")
        checks[label] = B.chk(value, f"|component on each other gate x effective amount x the gate's own typical "
                                     f"on-activity| / that other gate's typical on-activity <= gate_crosstalk_max "
                                     f"{limit}", not bad)
    return checks


def _reverse_ops(ops):
    """The ops in reverse order, except that an add_unit op is moved to just before the first op that uses its unit
    (a shift gated by it, or a detector reading it) when the reversal would put it after that op. Returns (ops, the
    names of the moved add_units)."""
    rev = ops[::-1]
    adds = {o.get("name"): o for o in rev if o.get("op") == "add_unit"}
    out, placed, moved = [], set(), []

    def place(o):
        for k in _unit_refs(o):
            n = k[2:]
            if n in adds and n not in placed:
                moved.append(n)
                placed.add(n)
                place(adds[n])
                out.append(adds[n])
        if o.get("op") == "add_unit":
            if o.get("name") in placed:
                return
            placed.add(o.get("name"))
        out.append(o)
    for o in rev:
        if o.get("op") == "add_unit" and o.get("name") in placed:
            continue
        place(o)
    return out, moved


def _added_order(pol):
    """{layer: [appended unit indices in add order by name]} of a policy's added units."""
    return {L: {n: list(u["units"]) for n, u in d.items()} for L, d in edit.added_units(pol).items()}


def _align_added(a, b):
    """b's weights with its appended units permuted into a's order (by unit name), so two policies that added the
    same units in a different order compare unit by unit. Returns the state dict of b, aligned."""
    sd = {k: v.clone() for k, v in b.state_dict().items()}
    ua, ub = _added_order(a), _added_order(b)
    for L, names in ua.items():
        if L not in ub:
            continue
        n = edit.width(b, L)
        perm = list(range(n))
        src = [i for nm in names for i in ub[L].get(nm, [])]
        dst = [i for nm in names for i in names[nm]]
        if len(src) != len(dst):
            continue
        for d_, s_ in zip(dst, src):
            perm[d_] = s_
        kp = edit._k_producing(b, L)
        layers = [k for k in sd if k.startswith(f"layers.{kp}.")] + [k for k in sd if k.startswith(f"layers.{kp + 1}.")]
        for k in layers:
            t = sd[k]
            if k.startswith(f"layers.{kp}."):          # producing Linear: rows (and bias)
                sd[k] = t[perm] if t.shape[0] == n else t
            elif t.dim() == 2 and t.shape[1] == n:      # reading Linear: columns
                sd[k] = t[:, perm]
    return sd


def order_independent(pol, ops, tol):
    """plan-check `order_independent` (information, always ok): the ops applied in reverse order give the same
    weights within `tol` (order_rel_tol) relative; records the largest difference. An add_unit op that the reversal
    would put after an op using its unit is moved to just before that op (listed in add_units_moved_before_first_use);
    added units are compared by name, so the order they were appended in doesn't count as a difference."""
    rops, moved = _reverse_ops(ops)
    need = f"information: the ops applied in reverse order give the same weights (within {tol} relative)"
    try:
        pa, pb = edit.apply(pol, ops)[0], edit.apply(pol, rops)[0]
        a, b = pa.state_dict(), _align_added(pa, pb)
    except (ValueError, KeyError, IndexError) as ex:
        return B.chk({"error": str(ex)}, need, True)
    mabs = mrel = 0.0
    for k in a:
        if not a[k].numel():
            continue
        d = float((a[k].double() - b[k].double()).abs().max())
        scale = float(a[k].double().abs().max())
        mabs, mrel = max(mabs, d), max(mrel, d / scale if scale > 0 else d)
    return B.chk({"max_abs_difference": mabs, "max_relative_difference": mrel, "within_tolerance": mrel <= tol,
                  **({"add_units_moved_before_first_use": moved} if moved else {})}, need, True)


def _plan_sha1(d):
    import hashlib
    p = d / "plan.yaml"
    return hashlib.sha1(p.read_bytes()).hexdigest()[:12] if p.exists() else None


def corrected_prediction(d):
    """plan-check's corrected prediction for this edit ({member: value}), or {} when there is none or plan.yaml
    changed since plan-check wrote it."""
    pc = B.read_yaml(d / "plan_check.yaml", {}) or {}
    if not pc.get("corrected") or pc.get("plan_sha1") != _plan_sha1(d):
        return {}
    return dict(pc["corrected"])


def plan_size(pol, ops, cs, by_card):
    """(value, ok) of plan-check's size check: what the plan actually touches. Scale / bias ops: distinct units
    (<= 5, more only when they all come from coupled-set cards). add_unit: the units appended (2 per step unit, 1 per
    ramp). Shift: a direction, reported with the number of units of the next layer whose bias (ungated) or gate column
    (gated) it changes. flip_input: the input, its first-layer column and the first layer's biases. Shift, add_unit
    and flip_input ops are not limited by the 5-unit rule."""
    units = {(o["layer"], o["unit"]) for o in ops if o["op"] in ("scale_out", "scale_unit", "bias") and "unit" in o}
    unit_cards = [c for c, cops in by_card.items() if any(o["op"] in ("scale_out", "scale_unit", "bias") for o in cops)]
    set_only = bool(unit_cards) and all(cs.get(c, {}).get("kind") == "set" for c in unit_cards)
    added, shifts, flips = [], [], []
    cur = pol
    for i, o in enumerate(ops):
        if o["op"] == "flip_input":
            flips.append(f"input {o.get('card') or o.get('input')} flipped by {o.get('amount', 1.0)} (its first-layer "
                         f"column and the first layer's biases; no hidden unit's own weights)")
        elif o["op"] == "add_unit":
            shape = (o.get("detector") or {}).get("shape", "step")
            added.append({"unit": f"U.{o.get('name')}", "layer": o["layer"], "appended": 2 if shape == "step" else 1})
        elif o["op"] == "shift":
            try:
                cur = edit.apply(pol, ops[:i])[0] if i else pol
                k = edit._k_reading(cur, o["layer"])
                delta = cur.layers[k].weight.data.double().numpy() @ edit.dense_vector(cur, o)
                n = int((np.abs(delta) > 0).sum())
            except (ValueError, IndexError, KeyError):
                n = None
            nxt = cur.hidden_names[edit._k_reading(cur, o["layer"])] if edit._k_reading(cur, o["layer"]) < len(cur.hidden_names)                 else "output"
            where = "gate column" if o.get("gate") is not None else "bias"
            shifts.append(f"direction {o.get('card') or o['layer']} ({n} units touched in the next layer's {where}: {nxt})")
    value = {"scaled_or_biased_units": len(units),
             "added_units": sum(a["appended"] for a in added), **({"added": added} if added else {}),
             **({"shifts": shifts} if shifts else {}), **({"flips": flips} if flips else {})}
    return value, len(units) <= 5 or set_only


# ---------------------------------------------------------------- step 8

def edit_check(ctx, args):
    task, T = ctx["task"], ctx["T"]
    gdir, g, r = open_group(ctx, args.group, ["7_plan"], args.force_reason)
    d = gdir / "edits" / args.name
    req, plan = B.read_yaml(d / "request.yaml"), B.read_yaml(d / "plan.yaml")
    ops = resolve_ops(task, plan["ops"], ctx["run"], ctx.get("root"))
    pol = r.base
    # a shift gated by U.<name> whose add_unit op the plan leaves out: the group's U.<name> card at amount 0
    ops = with_gate_units(gdir, task, pol, ops, ops, ctx.get("root"))
    s = seeds(ctx, "val_rollouts")
    nm = names(g)
    base, new = r.stats(s), r.stats(s, None, ops)
    e = B.effects(base, new, nm)
    checks = {}
    pred = plan.get("prediction") or {}
    corr = corrected_prediction(d)
    for c in req["change"]:
        mn, sign = c["member"], (-1 if c["direction"] == "decrease" else 1)
        size, gtol = c.get("size", 0.2), T["goal_tolerance"]
        checks[f"goal:{mn}"] = B.chk({"measured": e[mn], "requested_size": size, "direction": c["direction"],
                                      "tolerance": gtol},
                                     f"{c['direction']} by >= (1 - {gtol}) x {size} = {round((1 - gtol) * size, 6)}",
                                     goal_met(e[mn], c["direction"], size, gtol))
        if mn in corr and corr[mn] is not None:
            # plan-check found the combined edit off the sum of singles: its combined run is the prediction to beat
            p = corr[mn]
            checks[f"predicted:{mn}"] = B.chk({"actual": e[mn], "predicted": pred.get(mn), "corrected_prediction": p,
                                               "compared_with": "corrected (plan_check.yaml)"},
                                              f"within {T['prediction_tol']:.0%} of the corrected prediction",
                                              abs(e[mn] - p) <= T["prediction_tol"] * abs(p))
        elif mn in pred and pred[mn]:
            p = pred[mn]
            checks[f"predicted:{mn}"] = B.chk({"actual": e[mn], "predicted": p, "compared_with": "plan.yaml prediction"},
                                              f"within {T['prediction_tol']:.0%} of the prediction",
                                              abs(e[mn] - p) <= T["prediction_tol"] * abs(p))
    for k in req.get("keep", []):
        if k == "return":
            continue
        t, src = keep_tol(g, T, k)
        checks[f"keep:{k}"] = B.chk(e[k], f"|change| <= {round(t, 6)} ({src})", np.isfinite(e[k]) and abs(e[k]) <= t)
    redef = request_redefines(req)
    checks.update(edit_safety_checks(base, new, T, redef))
    # random edits of the same shape on non-candidate live units
    primary = req["change"][0]
    pm, psign = primary["member"], (-1 if primary["direction"] == "decrease" else 1)
    train = bank.load(ctx["run"], "train")["obs"]
    _, acts, _ = forward(pol, train)
    cand_units = {(c["layer"], u) for c in B.cards(gdir) for u in (c.get("units") or [])}
    rng = np.random.default_rng(0)
    rand_edits = []
    # flip_input: the random baseline flips the OTHER 0/1 inputs (not in the plan) at the same amount
    flipped = [o["input"] for o in ops if o["op"] == "flip_input"]
    flip_pool = [i for i in binary_inputs(task, ctx["run"]) if i not in flipped] if flipped else []
    flip_pool = [flip_pool[i] for i in rng.permutation(len(flip_pool))]
    flip_weak = (f"the random baseline for flip_input is the other 0/1 inputs flipped at the same amount, and there "
                 f"{'is' if len(flip_pool) == 1 else 'are'} only {len(flip_pool)} (< 5): "
                 f"{[_input_name(task, i) for i in flip_pool]}") if flipped and len(flip_pool) < 5 else None
    for j in range(args.random):
        mapping = {}
        rops = []
        for o in ops:
            if o["op"] == "flip_input":
                if flip_pool:             # several flip ops: different other inputs where there are enough
                    k = flipped.index(o["input"])
                    rops.append({**o, "input": int(flip_pool[(j + k) % len(flip_pool)])})
                continue                         # no other 0/1 input: the random edit leaves the inputs alone
            if o["op"] == "add_unit":
                # the same detector and amount; a random action vector of the same norm
                try:
                    kind, vec = edit.unit_action(pol, o)
                except ValueError:
                    kind, vec = None, None
                if vec is None or not np.linalg.norm(vec) > 0 or float(o.get("amount", 1.0)) == 0.0:
                    rops.append(o)
                    continue
                rv = rng.standard_normal(len(vec))
                rv = rv / np.linalg.norm(rv) * np.linalg.norm(vec)
                rops.append({**o, "action": {"push": {str(i): float(x) for i, x in enumerate(rv)}} if kind == "push"
                             else {"shift": {"vector": rv.tolist()}}})
                continue
            if o["op"] == "shift":
                # a random direction in the same layer with the same length, same amount and gate
                v = edit.dense_vector(pol, o)
                rv = rng.standard_normal(len(v))
                rops.append({**o, "vector": (rv / np.linalg.norm(rv) * np.linalg.norm(v)).tolist()})
                continue
            k = (o["layer"], o["unit"])
            if k not in mapping:
                pool = [u for u in live_units(acts, o["layer"]) if (o["layer"], int(u)) not in cand_units
                        and int(u) not in [v for (L, _), v in mapping.items() if L == o["layer"]]]
                mapping[k] = int(rng.choice(pool))
            rops.append({**o, "unit": mapping[k]})
        rand_edits.append(rops)
    rs = r.many_edits(s, rand_edits)
    r_safe = [B.safe(x, base, T, redefines=redef) for x in rs]
    r_eff = [B.effects(base, x, nm) for x in rs]
    n_safe = int(sum(r_safe))
    # `beats_random` for the first requested member (its key as before), `beats_random:<member>` for every other one:
    # the same random edits, each member's change signed toward its own request
    multi = len({c["member"] for c in req["change"]}) > 1
    for i, c in enumerate(req["change"]):
        mn, sg = c["member"], (-1 if c["direction"] == "decrease" else 1)
        if i and mn == pm:
            continue
        best_safe = max([sg * x[mn] for x, ok in zip(r_eff, r_safe) if ok], default=None)
        bc = beats_random_check(
            sg * e[mn], best_safe, n_safe, int(T.get("min_safe_random", 5)), n_random=len(rs),
            extra_value={"flip_input_baseline": [_input_name(task, i) for i in flip_pool]} if flipped else None,
            extra_weak=flip_weak)
        if multi:      # several members: per member is information; `beats_random:joint` decides
            bc = {**bc, "ok": True, "value": {**bc["value"], "beaten_on_this_member": not bc["ok"]},
                  "need": "information (a random edit only beats a multi-member edit if it is as good on every "
                          "requested member: beats_random:joint)"}
        checks["beats_random" if i == 0 else f"beats_random:{mn}"] = bc
    if multi:
        signs = {c["member"]: (-1 if c["direction"] == "decrease" else 1) for c in req["change"]}
        dom = sum(1 for x, ok in zip(r_eff, r_safe)
                  if ok and all(sg * x[m] >= sg * e[m] for m, sg in signs.items()))
        jc = beats_random_check(0.0, (0.0 if dom else None), n_safe, int(T.get("min_safe_random", 5)),
                                n_random=len(rs), extra_weak=flip_weak)
        jc["value"] = {"dominating_random_edits": dom, "safe_random": n_safe, "random_edits": len(rs),
                       "members": sorted(signs)}
        jc["need"] = ("no safe random edit of the same shape is as good as the edit on every requested member "
                      f"(>= {int(T.get('min_safe_random', 5))} safe random edits to compare with)")
        checks["beats_random:joint"] = jc
    # cards still hold on the val states
    edited, log = edit.apply(pol, ops)
    val = bank.load(ctx["run"], "val")["obs"]
    vals = variable_values(val, task.variables)
    _, A1, a1 = forward(edited, val)
    _, _, a0 = forward(pol, val)
    tidx = sorted({i for c in req["change"] for i in targets_idx(task, member(g, c["member"]))})
    if pol.discrete:
        unintended_state = (a0 != a1) & ~(np.isin(a0, tidx) | np.isin(a1, tidx))
    else:
        dd = np.abs(a1 - a0)
        others = [i for i in range(dd.shape[1]) if i not in tidx]
        unintended_state = (dd[:, others].max(1) > T["continuous_change_tol"]) if others else np.zeros(len(val), bool)
    from .conditions import eval_condition
    rows = []
    for c in B.cards(gdir):
        for mn, mech in (c.get("mechanism") or {}).items():
            if not mech.get("verified") or not mech.get("fires_when") or mech.get("fires_when") == "always":
                continue
            us = c["units"]
            a = A1[c["layer"]][:, us].mean(1)
            fires = a > (mech.get("fire_threshold") if mech.get("fire_threshold") is not None else analysis.fire_threshold(a))
            m_ = B.mcc_of(mech["fires_when"], val, task.variables, fires)
            cond = mech.get("matters_when") or mech["fires_when"]
            msk = eval_condition(cond, vals)
            un = float(unintended_state[msk].mean()) if msk.any() else 0.0
            ok = m_ >= T["activation_mcc"] and un <= T["edit_max_unintended"]
            rows.append({"card": c["id"], "member": mn, "mcc": round(m_, 3), "unintended": round(un, 3), "ok": ok})
    in_plan = {o.get("name") for o in ops if o["op"] == "add_unit"}
    for c in B.cards(gdir):
        if not _is_new_unit(c) or c["id"][2:] not in in_plan:
            continue
        from .conditions import mcc as _mcc
        s_u = np.asarray(edit.unit_activity(edited, A1, c["id"]), float)
        want = np.asarray(eval_condition(c["intended"], vals), bool)
        m_ = float(_mcc(want, s_u > 0.5))
        off = float((s_u[~want] > 0.01).mean()) if (~want).any() else 0.0
        ok = m_ >= T.get("unit_min_mcc", 0.9) and off <= T.get("unit_max_off_target", 0.01)
        for mn in (c.get("mechanism") or {}):
            rows.append({"card": c["id"], "member": mn, "mcc": round(m_, 3), "off_target": round(off, 4), "ok": ok})
    checks["cards_hold"] = B.chk_weak(f"{sum(x['ok'] for x in rows)}/{len(rows)}",
                                      "every verified card's fires_when still holds; <= 5% unintended changes where it applies; "
                                      "new units in the plan still detect their intended condition",
                                      all(x["ok"] for x in rows),
                                      None if rows else "nothing to check: no verified card with a fires_when condition")
    checks["undo_exact"] = undo_exact_check(edit.identical(edit.undo(edited, log), pol))
    passed = all(c["ok"] for c in checks.values())
    fails = [k for k, c in checks.items() if not c["ok"]]
    weak = B.weak_checks(checks)
    if args.save:
        # the layer candidate (edit-accept appends it to the stack): self-contained ops, no weights file
        lops = versions.resolve_layer_ops(pol, plan["ops"], task, ctx.get("root"), run=ctx["run"], gdir=gdir)
        if not edit.identical(edit.apply(pol, lops)[0], edited):
            raise SystemExit("edit-check --save: the resolved layer ops don't give the checked weights; not saved")
        p7 = B.status(gdir).get("checkpoints", {}).get("7_plan") or {}
        approved = ((p7.get("checks") or {}).get("user_approved") or {}).get("value") if p7.get("edit") == args.name \
            else None
        (d / "layer.json").write_text(json.dumps(versions.plain(
            {"parent": ctx.get("version"), "group": g["name"], "name": args.name, "request": req, "plan": plan,
             "verdict": {"passed": passed, "failed": fails, "weak_checks": weak}, "approved_by": approved,
             "after": policy_hash(edited), "ops": lops}), indent=1))
        (d / "edit_log.json").write_text(json.dumps({"ops": log, "base_weights": policy_hash(pol)}, indent=1, default=float))
        B.write_yaml(d / "edit_card.yaml", {"request": req, "plan": plan,
                                            **({"corrected_prediction": corr} if corr else {}),
                                            "effects_val": e, "checks": checks,
                                            "weak_checks": weak, "card_checks": rows, "passed": passed,
                                            "base_weights": policy_hash(pol), "version": ctx.get("version")})
        for cid, cops in _group_ops_by_card(plan, ops).items():
            card = B.load_card(gdir, cid)
            if card is not None:
                card.setdefault("observed_edits", []).append({"edit": args.name, "ops": cops, "effects_val": B._plain(e)})
                B.write_yaml(B.card_path(gdir, cid), card)
    retries = len([h for h in B.status(gdir)["history"] if h["step"] == "8_edit" and not h["passed"]])
    if passed:
        nxt = f"report; edit-accept --group {g['name']} --name {args.name} if the user wants to build further edits on it"
        if weak:
            nxt = f"report (say that {', '.join(weak)} {'is' if len(weak) == 1 else 'are'} weak, not passed); " + nxt[len("report; "):]
    elif retries >= 2:
        nxt = "2 retries used: stop and report the best result and what blocked it"
    elif any(f.startswith("keep") or f == "cards_hold" for f in fails):
        nxt = "a protected behavior or card broke: back to step 7, avoid or compensate that candidate"
    elif any(f == "beats_random" or f.startswith("beats_random:") for f in fails):
        nxt = "the rulebook didn't help for this request: say so honestly"
    else:
        nxt = "back to step 7 with this data point (goal or prediction missed)"
    B.record(gdir, "8_edit", passed, checks, nxt, {"edit": args.name, "weak_checks": weak})
    return {"passed": passed, "failed": fails, "weak_checks": weak, "effects_val": B._plain(e), "checks": checks,
            "card_checks_failing": [x for x in rows if not x["ok"]], "next": nxt}


def _group_ops_by_card(plan, ops):
    out = {}
    for cid in plan.get("cards", []):
        if cid.startswith(("D.", "U.", "I.")):
            out[cid] = [o for o in ops if o.get("card") == cid]
            continue
        layer, us = B.parse_cand(cid)
        out[cid] = [o for o in ops if o.get("layer") == layer and o.get("unit") in us]
    return out


def edit_accept(ctx, args):
    """Append a checked edit to the run's stack as a layer (armedit.versions): later commands load the new active
    version. The edit's saved edit-check (edits/<name>/layer.json, from edit-check --save) must have passed, unless
    --force-reason (logged to decisions.md), and must have been built on the active version. Cards keep the version
    they were measured on; `status` lists cards measured on another version."""
    gdir = B.group_dir(ctx["run"], args.group)
    d = gdir / "edits" / args.name
    cand = d / "layer.json"
    if not cand.exists():
        raise SystemExit("run edit-check --save first" + (" (this edit was saved before versioning: its "
                                                          "policy_edited.pt is not a layer; re-run edit-check --save)"
                                                          if (d / "policy_edited.pt").exists() else ""))
    lay = json.loads(cand.read_text())
    verdict = lay.get("verdict") or {}
    if not verdict.get("passed"):
        if not args.force_reason:
            raise SystemExit(json.dumps({"refused": True, "why": f"the saved edit-check of {args.name} has not passed",
                                         "failed": verdict.get("failed"),
                                         "how": "fix the edit and re-run edit-check --save, or re-run with "
                                                "--force-reason '<why>' (logged to decisions.md)"}))
        B.decision(gdir, f"accepted edit {args.name} although its edit-check failed {verdict.get('failed')}: "
                         f"{args.force_reason}")
    stack = versions.Stack.load(ctx["run"])
    if stack.checked_out():
        raise SystemExit(f"edit-accept: {stack.checked_out()}; layers are added on top of the head only (linear "
                         f"history)")
    if lay.get("parent") != stack.active:
        raise SystemExit(f"the stack moved since edit-check; re-run edit-check (the edit was checked on "
                         f"{lay.get('parent')}, the active version is {stack.active})")
    fields = {k: lay.get(k) for k in ("group", "name", "request", "plan", "verdict", "approved_by", "after")}
    fields["group"], fields["name"] = args.group, args.name
    if args.force_reason and not verdict.get("passed"):
        fields["forced"] = args.force_reason
    t = copy.copy(ctx["task"])
    t.base = None                                  # the stack's base: the task's default policy (or a merged file)
    try:
        _, base = versions.run_base(ctx["run"], t.load_policy)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"edit-accept: cannot read this run's stack: {e}") from None
    lp = None
    try:
        lid = versions.edit_id(lay["parent"], lay["ops"])
        lp = versions.layer_path(ctx["run"], lid)
        had = lp.exists()
        layer = stack.append(versions.make_layer(lay["parent"], lay["ops"], **fields))
        # build the new version before saving the stack, as the version commands do: a layer that doesn't replay
        # is refused and nothing is saved
        versions.effective_policy(ctx["run"], base, stack)
    except ValueError as e:
        if lp is not None and not had and lp.exists():
            lp.unlink()
        raise SystemExit(f"edit-accept: {e}; nothing changed") from None
    stack.save()
    return {"accepted": layer["id"], "version": stack.active,
            "note": "cards measured on another version are now stale; `status` lists them. Re-run check-rule/coupling/"
                    "sensitivity for the cards a new request relies on."}


def show_status(ctx, args):
    gdir = B.group_dir(ctx["run"], args.group)
    if (gdir / "group.yaml").exists():
        mark_unit_free(gdir)                         # steps 2 / 2b don't apply to a group of new units / directions only
        _record_cards(gdir, B.load_group(gdir))      # recompute steps 3-5 from the cards and gaps as they are now
    st = B.status(gdir)
    cur = policy_hash(ctx["task"].load_policy())
    ver = ctx.get("version")
    # a section measured with a version is stale on another version; one with only a weights hash (measured before
    # versioning) compares the weights hash, as before
    stale = sorted({c["id"] for c in B.cards(gdir) for sec, w in (c.get("weights") or {}).items()
                    if ((c.get("version") or {}).get(sec) != ver if (c.get("version") or {}).get(sec) else w != cur)})
    return {"group": args.group, "current": st.get("current"), "next": st.get("next"),
            "checkpoints": {k: {"passed": v["passed"], "failed": [c for c, x in v["checks"].items() if not x.get("ok")],
                                **({"not_applicable": v.get("reason") or True} if v.get("not_applicable") else {}),
                                **({"weak": v["weak_checks"]} if v.get("weak_checks") else {}),
                                **({"info": v["info"]} if v.get("info") else {})}
                            for k, v in st.get("checkpoints", {}).items()},
            "final_evals": st.get("final_evals"), "stale_cards": stale, "weights": cur, "version": ver,
            "unverified_layers": _unverified_layers(ctx)}


def _unverified_layers(ctx):
    """The active version's enabled layers marked unverified (the layers below them changed; `verify --edit`)."""
    if ctx.get("version") is None or not (versions.versions_dir(ctx["run"]) / "stack.yaml").exists():
        return []
    st = versions.Stack.load(ctx["run"])
    ids = set(st.enabled_ids())
    return [x["id"] for x in st.layers if x["id"] in ids and x.get("unverified")]
