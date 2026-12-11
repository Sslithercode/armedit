"""Two-level side-effect check for an edit, on the fixed val states (same states before and after).

Level 1, description preserved: each rule's fires_when still predicts its unit's firing (MCC), and
    for last-layer units the sign of its push on each listed output is unchanged.
Level 2, behavior preserved where each rule applies: on the states where a rule's condition holds,
    the share of states whose action changed in a way the request does not allow stays small.

What counts as "allowed" comes from the request:
    discrete:   {"target": action index, "direction": "decrease"|"increase"}; decrease allows
                target -> other, increase allows other -> target
    continuous: {"target": dim index, "direction": ...}; allows the target dim to move that way;
                any other dim moving more than continuous_change_tol, or the target moving the
                wrong way by more than the tolerance, is unintended

Importance shifts (how much switching a unit off hurts) are NOT side effects: an edit that changes
behavior on purpose usually changes how much the policy depends on other units. Report them with
`armedit final-eval`-style checks if asked, as information.

Caveat: lowering a weight that pushes UP the target can only move actions away from the target,
so level 2 cannot fail for that edit type; the informative evidence is then WHERE changes land.
"""

import numpy as np

from .analysis import forward, readout_push
from .conditions import eval_condition, mcc, variable_values


def _condition(r):
    if r["kind"] in ("neuron", "regime"):
        return r.get("fires_when")
    if r["kind"] == "multi_job":
        return r.get("matters_when") or r.get("fires_when")
    return None


def check(original, edited, rules, obs, variables, actions, request, T):
    vals = variable_values(obs, variables)
    _, acts0, a0 = forward(original, obs)
    _, acts1, a1 = forward(edited, obs)
    tol = T["continuous_change_tol"]
    t, up = request["target"], request["direction"] == "increase"
    if original.discrete:
        changed = a0 != a1
        allowed = (a1 == t) & (a0 != t) if up else (a0 == t) & (a1 != t)
        unintended = changed & ~allowed
    else:
        d = a1 - a0
        others = np.delete(np.abs(d), t, axis=1).max(1) if d.shape[1] > 1 else np.zeros(len(d))
        wrong = (d[:, t] < -tol) if up else (d[:, t] > tol)
        changed = np.abs(d).max(1) > tol
        unintended = (others > tol) | wrong
    rows = []
    for r in rules:
        row, fails = {"id": r["id"], "kind": r["kind"]}, []
        b = r["units"]["basis"]
        if r["kind"] in ("neuron", "multi_job") and isinstance(b, list) and len(b) == 1:
            layer, j = r["units"]["layer"], int(b[0][1:])
            fires = acts1[layer][:, j] > r.get("fire_threshold", 0.0)
            row["mcc"] = round(mcc(eval_condition(r["fires_when"], vals), fires), 3)
            if row["mcc"] < T["activation_mcc"]:
                fails.append("fires_when")
            p0, p1 = readout_push(original, layer, j, 1.0, actions), readout_push(edited, layer, j, 1.0, actions)
            if p0 and r.get("effect"):
                flipped = [a for a in r["effect"] if a in p0 and np.sign(p0[a]) != np.sign(p1[a])]
                if flipped:
                    row["effect_flipped"] = flipped
                    fails.append("effect")
        cond = _condition(r)
        if cond:
            m = eval_condition(cond, vals)
            row.update(states=int(m.sum()), changed=round(float(changed[m].mean()), 3) if m.any() else 0.0,
                       unintended=round(float(unintended[m].mean()), 3) if m.any() else 0.0)
            if row["unintended"] > T["edit_max_unintended"]:
                fails.append("behavior")
        row["passed"], row["failed"] = not fails, fails
        rows.append(row)
    overall = {"states": int(len(obs)), "changed": round(float(changed.mean()), 3),
               "unintended": round(float(unintended.mean()), 3)}
    if original.discrete:
        tr = {}
        for o, n in zip(a0[changed], a1[changed]):
            k = f"{actions[o]}->{actions[n]}"
            tr[k] = tr.get(k, 0) + 1
        overall["transitions"] = dict(sorted(tr.items(), key=lambda kv: -kv[1]))
    else:
        overall["mean_change_per_dim"] = dict(zip(actions, (a1 - a0).mean(0).round(4).tolist()))
    return rows, overall
