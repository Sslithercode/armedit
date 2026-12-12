"""State-level analysis on the fixed state bank (no rollouts): fast, deterministic.

Effect of an intervention on a set of states:
    discrete    regret: how much worse the new action is, by the ORIGINAL network's own scores
                (flip rate is misleading when top actions are near-tied), plus flip rate
    continuous  how far the action moves: mean L2 norm of the change, and per dimension
"""

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score, silhouette_score

from .conditions import fit_conjunction, mcc, variable_matrix, variable_values
from .interventions import compile_spec
from .policy import intervene


@torch.no_grad()
def forward(policy, obs, spec=None, variables=None):
    obs = np.asarray(obs, dtype=np.float32)
    with intervene(policy, compile_spec(spec, variables) if spec else []):
        raw, acts = policy(torch.as_tensor(obs), obs=obs, return_acts=True)
        act = policy.to_action(raw)
    return raw.numpy(), {k: v.numpy() for k, v in acts.items()}, act.numpy()


def effect(policy, raw0, a0, raw1, a1, mask=None):
    if mask is not None:
        raw0, a0, raw1, a1 = raw0[mask], a0[mask], raw1[mask], a1[mask]
    if len(a0) == 0:
        return {"score": 0.0}
    if policy.discrete:
        idx = np.arange(len(a0))
        reg = raw0[idx, a0] - raw0[idx, a1]
        return {"score": float(reg.mean()), "flip": float(np.mean(a0 != a1))}
    d = a1 - a0
    return {"score": float(np.linalg.norm(d, axis=1).mean()), "abs_per_dim": np.abs(d).mean(0).round(4).tolist(),
            "mean_per_dim": d.mean(0).round(4).tolist()}


def state_effect(policy, obs, spec, variables, mask=None):
    raw0, _, a0 = forward(policy, obs)
    raw1, _, a1 = forward(policy, obs, spec, variables)
    return effect(policy, raw0, a0, raw1, a1, mask)


def live_units(acts, layer):
    return np.flatnonzero((acts[layer] > 0).mean(0) > 0)


def unit_scores(policy, obs, layer, variables):
    """Zero each live unit on the given states; score each by state_effect."""
    raw0, acts, a0 = forward(policy, obs)
    live = live_units(acts, layer)
    scores = {}
    for j in live:
        raw1, _, a1 = forward(policy, obs, [{"layer": layer, "op": "zero", "units": [int(j)]}], variables)
        scores[int(j)] = effect(policy, raw0, a0, raw1, a1)["score"]
    return scores, (acts[layer] > 0).mean(0), live


def null_state_scores(policy, obs, layer, variables, n=20, seed=0):
    """Calibration: effect of removing random directions and zeroing random live units."""
    rng = np.random.default_rng(seed)
    raw0, acts, a0 = forward(policy, obs)
    A = acts[layer]
    mu = A.mean(0)
    live = live_units(acts, layer)
    dirs, units = [], []
    for _ in range(n):
        v = rng.standard_normal(A.shape[1])
        raw1, _, a1 = forward(policy, obs, [{"layer": layer, "op": "remove", "vector": v.tolist(), "mean": mu.tolist()}], variables)
        dirs.append(effect(policy, raw0, a0, raw1, a1)["score"])
        j = int(rng.choice(live))
        raw1, _, a1 = forward(policy, obs, [{"layer": layer, "op": "zero", "units": [j]}], variables)
        units.append(effect(policy, raw0, a0, raw1, a1)["score"])
    out = {"random_direction_score": [float(np.mean(dirs)), float(np.percentile(dirs, 95))],
           "random_unit_score": [float(np.mean(units)), float(np.percentile(units, 95))]}
    if policy.discrete:
        s = np.sort(raw0, 1)
        gap = s[:, -1] - s[:, -2]
        out["top2_gap"] = {"median": float(np.median(gap)), "p10": float(np.percentile(gap, 10)),
                           "scale_median_top": float(np.median(s[:, -1]))}
    return out


def fire_threshold(a):
    pos = a[a > 0]
    return 0.5 * float(pos.mean()) if len(pos) else 0.0


def readout_push(policy, layer, j, typical, actions):
    """Direct push of unit j on each output when it fires at its typical level (last hidden layer only).
    Discrete: relative to the mean over actions (only differences between actions matter)."""
    if layer != policy.hidden_names[-1]:
        return None
    w = policy.layers[-1].weight.detach().numpy()[:, j]
    if policy.discrete:
        w = w - w.mean()
    return {a: round(float(w[i] * typical), 3) for i, a in enumerate(actions)}


def tonic_formula(policy, layer, j, train_obs, val_obs, variables, n_terms=3):
    _, a_tr, _ = forward(policy, train_obs)
    _, a_va, _ = forward(policy, val_obs)
    y_tr, y_va = a_tr[layer][:, j], a_va[layer][:, j]
    names = list(variables)
    X_tr, X_va = variable_matrix(train_obs, variables), variable_matrix(val_obs, variables)
    full = LinearRegression().fit(X_tr, y_tr)
    top = np.argsort(-np.abs(full.coef_ * X_tr.std(0)))[:n_terms]
    m = LinearRegression().fit(X_tr[:, top], y_tr)
    terms = " ".join(f"{c:+.3f}*{names[i]}" for i, c in zip(top, m.coef_))
    formula = f"max(0, {m.intercept_:.3f} {terms})"
    return {"formula": formula, "r2_val": float(r2_score(y_va, np.maximum(0, m.predict(X_va[:, top]))))}


def jobs_hint(Z, kmax=4, seed=0):
    best = (None, 1)
    for k in range(2, kmax + 1):
        if len(Z) < 40:
            break
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Z)
        if min(np.bincount(km.labels_)) < 20:
            continue
        s = silhouette_score(Z, km.labels_, sample_size=min(2000, len(Z)), random_state=seed)
        if best[0] is None or s > best[0]:
            best = (float(s), k)
    return {"best_silhouette": best[0], "k": best[1]}


def profile(policy, layer, j, train_obs, val_obs, variables, actions, tonic_frac=0.8):
    raw_va, a_va, act_va = forward(policy, val_obs)
    _, a_tr, _ = forward(policy, train_obs)
    x_tr, x_va = a_tr[layer][:, j], a_va[layer][:, j]
    thr = fire_threshold(x_tr)
    on_tr, on_va = x_tr > thr, x_va > thr
    names = list(variables)
    X_tr = variable_matrix(train_obs, variables)
    sd = X_tr.std(0) + 1e-9
    shift = {}
    if on_tr.any() and (~on_tr).any():
        shift = {n: round(float((X_tr[on_tr, i].mean() - X_tr[~on_tr, i].mean()) / sd[i]), 2) for i, n in enumerate(names)}
    out = {"unit": f"{layer}.n{j}", "fire_threshold": round(thr, 4), "fires_frac_train": float(on_tr.mean()),
           "fires_frac_val": float(on_va.mean()), "tonic": bool(on_va.mean() > tonic_frac),
           "state_shift_when_firing": dict(sorted(shift.items(), key=lambda kv: -abs(kv[1]))[:5])}
    if on_tr.any() and (~on_tr).any():
        cond, m_tr = fit_conjunction(on_tr, train_obs, variables)
        from .conditions import eval_condition
        out["suggested_fires_when"] = cond
        out["mcc_train"] = round(m_tr, 3)
        out["mcc_val"] = round(mcc(eval_condition(cond, variable_values(val_obs, variables)), on_va), 3) if cond else 0.0
    if out["tonic"]:
        out["suggested_strength"] = tonic_formula(policy, layer, j, train_obs, val_obs, variables)
    typical = float(x_tr[on_tr].mean()) if on_tr.any() else 0.0
    out["readout_push"] = readout_push(policy, layer, j, typical, actions)
    spec = [{"layer": layer, "op": "zero", "units": [int(j)]}]
    raw1, _, act1 = forward(policy, val_obs, spec, variables)
    out["switch_off_effect_when_firing"] = effect(policy, raw_va, act_va, raw1, act1, on_va)
    out["switch_off_effect_when_silent"] = effect(policy, raw_va, act_va, raw1, act1, ~on_va)
    if policy.discrete:
        trans = {}
        for b, n in zip(act_va[on_va], act1[on_va]):
            if b != n:
                k = f"{actions[b]}->{actions[n]}"
                trans[k] = trans.get(k, 0) + 1
        out["action_changes_when_firing"] = dict(sorted(trans.items(), key=lambda kv: -kv[1])[:5])
    if on_tr.sum() >= 40:
        Z = (X_tr[on_tr] - X_tr.mean(0)) / sd
        out["jobs_hint"] = jobs_hint(Z)
    return out


# ---------------------------------------------------------------- probes / directions

def encoding_direction(A, y, kind):
    if kind == "binary":
        delta = A[y == 1].mean(0) - A[y == 0].mean(0)
    else:
        yc = y - y.mean()
        delta = (A - A.mean(0)).T @ yc / (yc @ yc) * y.std()
    return delta / (np.linalg.norm(delta) + 1e-12), delta


def variable_fn(variables, variable):
    """(fn, kind) of a probe variable: a task variable, or a condition over them (`carry_red == 1 and
    grip_to_left_bin < 0.08`) read as a 0/1 binary variable. Anything else: ValueError listing the variables."""
    if variable in variables:
        return variables[variable]
    from .conditions import check_condition, eval_condition
    check_condition(variable, variables)
    return (lambda obs: eval_condition(variable, variable_values(obs, variables)).astype(float)), "binary"


def probe(policy, train_obs, val_obs, variables, layer, variable, n_random=20, seed=0, scope=None, min_r2=0.9,
          keep_fixed=None, inputs=None, zero_units=None):
    """Is `variable` readable from `layer` (probe vs best single neuron), and is it USED
    (removing / steering its encoding direction vs random directions)? `layer` may be "input" (the raw
    observation). `scope`: a condition; fit and test only on states where it holds.
    Also returns `shift_vector`: how the layer's activity changes per +1 of the variable (regression of
    each unit on the variable over the in-scope train states), the direction a `shift` edit moves along.
    `keep_fixed`: other variables held fixed while the variable moves (partial regression): each unit is
    fit on [variable] + keep_fixed and the shift is the variable's own coefficient. Only units that these
    variables determine almost completely (R^2 >= min_r2) are kept: those are other encodings of the same
    quantity (structural). A unit that merely correlates through the policy's behavior (e.g. it tilts
    while it drifts) has a lower R^2 and is left out.
    A keep_fixed entry may also be an INPUTS name (`inputs`: the task's input names) or an arithmetic expression of
    variables and inputs (`c_rot-q_rot`: + - * /, unary minus, numbers, parentheses; see armedit.expressions),
    recorded verbatim; anything else raises ValueError before any work.
    `zero_units`: unit indices of `layer` whose entries in the shift vector (`vector` and `vector_all`) are set to 0
    (e.g. other gates a gated shift must not move); recorded as `zero_units`.
    `variable` may also be a condition over the variables (`carry_red == 1 and grip_to_left_bin < 0.08`), probed as
    a 0/1 variable; an unknown name raises ValueError listing the variables."""
    fn, kind = variable_fn(variables, variable)
    cov_names = [v for v in (keep_fixed or []) if v != variable]
    if cov_names:
        from .expressions import compile_expr, quantities
        table = quantities(variables, inputs)
        cov_fns = [table[v] if v in table else compile_expr(v, table) for v in cov_names]
    else:
        cov_fns = []
    if scope:
        from .conditions import eval_condition
        train_obs = train_obs[eval_condition(scope, variable_values(train_obs, variables))]
        val_obs = val_obs[eval_condition(scope, variable_values(val_obs, variables))]
        if len(train_obs) < 20 or len(val_obs) < 10:
            raise ValueError(f"scope {scope!r} leaves too few states ({len(train_obs)} train, {len(val_obs)} val)")
    _, a_tr, _ = forward(policy, train_obs)
    raw_va, a_va, act_va = forward(policy, val_obs)
    if layer == "input":
        a_tr, a_va = {"input": np.asarray(train_obs, float)}, {"input": np.asarray(val_obs, float)}
    A_tr, A_va = a_tr[layer], a_va[layer]
    y_tr, y_va = np.asarray(fn(train_obs), float), np.asarray(fn(val_obs), float)
    if kind == "binary":
        clf = LogisticRegression(max_iter=2000).fit(A_tr, y_tr.astype(int))
        score = float(roc_auc_score(y_va, clf.decision_function(A_va)))
        singles = [max(roc_auc_score(y_va, A_va[:, k]), 1 - roc_auc_score(y_va, A_va[:, k])) if A_va[:, k].std() > 0 else 0.5
                   for k in range(A_va.shape[1])]
        metric = "auc"
    else:
        reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(A_tr, y_tr)
        score = float(r2_score(y_va, reg.predict(A_va)))
        singles = []
        for k in range(A_va.shape[1]):
            if A_tr[:, k].std() < 1e-9:
                singles.append(-1.0)
                continue
            m = LinearRegression().fit(A_tr[:, [k]], y_tr)
            singles.append(float(r2_score(y_va, m.predict(A_va[:, [k]]))))
        metric = "r2"
    best = int(np.argmax(singles))
    u, delta = encoding_direction(A_tr, y_tr, kind)
    per_unit = delta / (y_tr.std() + 1e-12) if kind != "binary" else delta     # change per +1 of the variable
    X = np.column_stack([y_tr] + [np.asarray(f(train_obs), float) for f in cov_fns])
    Xc = np.column_stack([np.ones(len(X)), X - X.mean(0)])
    coef, *_ = np.linalg.lstsq(Xc, A_tr - A_tr.mean(0), rcond=None)       # (1 + k) x units
    resid = (A_tr - A_tr.mean(0)) - Xc @ coef
    ss = ((A_tr - A_tr.mean(0)) ** 2).sum(0)
    r2_unit = np.where(ss > 1e-12, 1 - (resid ** 2).sum(0) / np.maximum(ss, 1e-12), 0.0)
    per_unit = coef[1]                                                     # change per +1 variable, others fixed
    keep = (r2_unit >= min_r2) & (ss > 1e-12)
    zero = sorted({int(u) for u in zero_units or []})
    bad = [u for u in zero if not 0 <= u < A_tr.shape[1]]
    if bad:
        raise ValueError(f"zero_units {bad} outside {layer} ({A_tr.shape[1]} units)")
    if zero:
        per_unit = per_unit.copy()
        per_unit[zero] = 0.0
    per_unit_kept = np.where(keep, per_unit, 0.0)
    mu = A_tr.mean(0)
    rm = lambda v: [{"layer": layer, "op": "remove", "vector": np.asarray(v).tolist(), "mean": mu.tolist()}]
    eff = lambda spec: effect(policy, raw_va, act_va, *(lambda r: (r[0], r[2]))(forward(policy, val_obs, spec, variables)))
    rng = np.random.default_rng(seed)
    if layer == "input":
        # raw inputs are separate quantities, so a random dense mix of them is not a fair null: remove single
        # input dimensions instead (each input once, or a random sample of n_random of them)
        dims = np.arange(len(mu)) if len(mu) <= max(n_random, 64) else rng.choice(len(mu), n_random, replace=False)
        rand = [eff(rm(np.eye(len(mu))[d]))["score"] for d in dims]
        null_kind = "single_input_dims"
    else:
        rand = [eff(rm(rng.standard_normal(len(mu))))["score"] for _ in range(n_random)]
        null_kind = "random_dense_directions"
    raw_up, _, act_up = forward(policy, val_obs, [{"layer": layer, "op": "shift", "vector": delta.tolist()}], variables)
    if policy.discrete:
        adv = lambda r: r - r.mean(1, keepdims=True)
        steer = (adv(raw_up) - adv(raw_va)).mean(0)
    else:
        steer = (act_up - act_va).mean(0)
    return {"layer": layer, "variable": variable, "metric": metric, "probe": score,
            "best_single_neuron": f"{layer}.n{best}", "best_single_score": float(singles[best]),
            "stored_as_direction": bool(score - singles[best] >= 0.15),
            "remove_direction_score": eff(rm(u))["score"], "remove_random_direction_score": float(np.mean(rand)),
            "used_beyond_random": bool(eff(rm(u))["score"] > np.percentile(rand, 95)),
            "null_kind": null_kind, "n_random": len(rand),
            "steer_plus_1sd": [round(float(x), 3) for x in steer],
            "states": {"train": int(len(train_obs)), "val": int(len(val_obs))}, "scope": scope,
            "direction_spec": rm(u),
            "shift_units_kept": int(keep.sum()), "min_r2": min_r2, "keep_fixed": cov_names,
            **({"zero_units": zero} if zero else {}),
            "shift_vector": {"layer": layer, "variable": variable, "scope": scope, "per": f"+1 {variable}",
                             "min_r2": min_r2, "keep_fixed": cov_names, **({"zero_units": zero} if zero else {}),
                             "vector": per_unit_kept.tolist(), "vector_all": per_unit.tolist(),
                             "r2": r2_unit.tolist(), "mean": mu.tolist()}}
