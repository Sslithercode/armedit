"""Tools for structure beyond single units: jobs (one unit, several situations), redundant groups,
trace (which earlier-layer units drive a unit; AND / OR), and regimes (operating modes).
"""

import itertools

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score

from .analysis import fire_threshold, forward
from .checks import zero
from .conditions import eval_condition, fit_conjunction, mcc, variable_matrix, variable_values

# ---------------------------------------------------------------- jobs


def split_jobs(runner, layer, j, train_obs, val_obs, seeds, threshold=None, kmax=4, min_silhouette=0.25,
               min_job_share=0.1, seed=0):
    task, policy = runner.task, runner.base
    _, a_tr, _ = forward(policy, train_obs)
    _, a_va, _ = forward(policy, val_obs)
    thr = threshold if threshold is not None else fire_threshold(a_tr[layer][:, j])
    on_tr, on_va = a_tr[layer][:, j] > thr, a_va[layer][:, j] > thr
    X = variable_matrix(train_obs, task.variables)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X[on_tr] - mu) / sd
    best = None
    for k in range(2, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        if min(np.bincount(km.labels_)) < 20:
            continue
        s = silhouette_score(Z, km.labels_, sample_size=min(3000, len(Z)), random_state=seed)
        if best is None or s > best[0]:
            best = (s, k, km)
    if best is None or best[0] < min_silhouette:
        return {"k": 1, "silhouette": None if best is None else round(float(best[0]), 3),
                "note": "firing states don't form separate clusters"}
    s, k, km = best
    labels = np.full(len(train_obs), -1)
    labels[on_tr] = km.labels_
    jobs = []
    for c in range(k):
        cond, _ = fit_conjunction(labels == c, train_obs, task.variables)
        jobs.append({"fires_when": cond, "share_of_firing": round(float(np.mean(km.labels_ == c)), 3)})
    union = " or ".join(f"({jb['fires_when']})" for jb in jobs)
    union_mcc = mcc(eval_condition(union, variable_values(val_obs, task.variables)), on_va)
    base = runner.stats(seeds)
    full = base["mean_return"] - runner.stats(seeds, zero(layer, [j]))["mean_return"]
    stats = runner.many(seeds, [zero(layer, [j], when=jb["fires_when"]) for jb in jobs])
    for jb, st in zip(jobs, stats):
        jb["damage_share"] = round(float((base["mean_return"] - st["mean_return"]) / (full or 1e-9)), 3)
        jb["matters"] = jb["damage_share"] >= min_job_share
    mattering = [jb["fires_when"] for jb in jobs if jb["matters"]]
    matters_when = None
    if mattering:
        matters_when = mattering[0] if len(mattering) == 1 else " or ".join(f"({c})" for c in mattering)
    return {"k": k, "silhouette": round(float(s), 3), "jobs": jobs, "fires_when": union,
            "fires_mcc_val": round(union_mcc, 3), "matters_when": matters_when, "full_drop": round(full, 1),
            "next": "check the rule with: armedit check-rule --task ... --unit ... --fires-when '<fires_when>' --matters-when '<matters_when>'"}


# ---------------------------------------------------------------- groups

def correlated_clusters(policy, obs, layer, min_corr=0.8, max_size=8):
    _, acts, _ = forward(policy, obs)
    A = acts[layer]
    live = np.flatnonzero(A.std(0) > 1e-6)
    C = np.corrcoef(A[:, live].T)
    D = np.clip(1 - C, 0, 2)
    np.fill_diagonal(D, 0)
    labels = fcluster(linkage(squareform(D, checks=False), method="average"), t=1 - min_corr, criterion="distance")
    out = []
    for c in np.unique(labels):
        members = live[labels == c]
        if 2 <= len(members) <= max_size:
            sub = C[np.ix_(labels == c, labels == c)]
            out.append({"members": [int(m) for m in members], "mean_corr": round(float(sub[np.triu_indices(len(members), 1)].mean()), 3)})
    return out


def describe_group(policy, layer, members, obs, variables):
    _, acts, _ = forward(policy, obs)
    m = acts[layer][:, members].mean(1)
    corr = {n: round(float(np.corrcoef(m, np.asarray(fn(obs), float))[0, 1]), 2) for n, (fn, _) in variables.items()}
    return dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:3])


# ---------------------------------------------------------------- trace

def trace(policy, layer, j, obs, threshold=None, top_k=6, variables=None):
    k = policy.hidden_names.index(layer)
    if k == 0:
        raise ValueError("trace needs a unit in layer 2 or later")
    src = policy.hidden_names[k - 1]
    W = policy.layers[k].weight.detach().numpy()[j]
    _, acts, _ = forward(policy, obs)
    a_src, a_t = acts[src], acts[layer][:, j]
    thr = threshold if threshold is not None else fire_threshold(a_t)
    fires = a_t > thr
    on, off = a_src[fires], a_src[~fires]
    delta = W * on.mean(0) - W * off.mean(0)
    drivers = [int(i) for i in np.argsort(-delta)[:top_k] if delta[i] > 0]
    typical = on.mean(0)

    def frac_on(o, spec):
        _, a, _ = forward(policy, o, spec, variables)
        return float(np.mean(a[layer][:, j] > thr)) if len(o) else 0.0
    necessity = {i: 1 - frac_on(obs[fires], [{"layer": src, "op": "zero", "units": [i]}]) for i in drivers}
    setv = lambda idx: [{"layer": src, "op": "set", "units": [i], "value": float(typical[i])} for i in idx]
    alone = {i: frac_on(obs[~fires], setv([i])) for i in drivers}
    pairs = []
    for a, b in itertools.combinations(drivers, 2):
        both = frac_on(obs[~fires], setv([a, b]))
        if max(alone[a], alone[b]) < 0.2 and both >= 0.5 and min(necessity[a], necessity[b]) >= 0.5:
            kind = "AND"
        elif min(alone[a], alone[b]) >= 0.5 and max(necessity[a], necessity[b]) < 0.2:
            kind = "OR"
        else:
            kind = "additive"
        pairs.append({"a": f"{src}.n{a}", "b": f"{src}.n{b}", "kind": kind, "both_on": round(both, 3)})
    pos = delta[delta > 0].sum()
    return {"target": f"{layer}.n{j}", "fires_frac": round(float(fires.mean()), 3),
            "drivers": [{"unit": f"{src}.n{i}", "weight": round(float(W[i]), 3), "gain": round(float(delta[i]), 3),
                         "role": "excites" if W[i] > 0 else "inhibits (fires when this goes quiet)",
                         "off_when_driver_zeroed": round(necessity[i], 3), "on_when_driver_alone": round(alone[i], 3)}
                        for i in drivers],
            "pair_kinds": {k2: sum(p["kind"] == k2 for p in pairs) for k2 in ("AND", "OR", "additive")},
            "pairs_not_additive": [p for p in pairs if p["kind"] != "additive"],
            "drivers_share_of_input_gain": round(float(delta[drivers].sum() / pos), 3) if pos > 0 else 0.0,
            "on_when_all_drivers_set": round(frac_on(obs[~fires], setv(drivers)), 3) if drivers else 0.0}


# ---------------------------------------------------------------- regimes

class Piecewise:
    def __init__(self, policy, layer, km, live, models):
        self.policy, self.layer, self.km, self.live, self.models = policy, layer, km, live, models

    def assign(self, obs):
        _, acts, _ = forward(self.policy, obs)
        return self.km.predict((acts[self.layer][:, self.live] > 0).astype(np.float32))

    def action(self, obs, labels):
        """Discrete: argmax of the predicted scores. Continuous: the predicted action, clipped.
        (Continuous controllers are fit to the action itself, not the pre-tanh output: saturated
        pre-tanh values are huge and would dominate the fit while not affecting behavior.)"""
        out = np.empty((len(obs), self.policy.layers[-1].out_features))
        for r in np.unique(labels):
            out[labels == r] = self.models[int(r)].predict(obs[labels == r])
        return out.argmax(1) if self.policy.discrete else np.clip(out, -1, 1)


def fit_regimes(policy, train_obs, layer, k, seed=0):
    raw, acts, act = forward(policy, train_obs)
    target = raw if policy.discrete else act
    live = np.flatnonzero((acts[layer] > 0).mean(0) > 0)
    P = (acts[layer][:, live] > 0).astype(np.float32)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(P)
    glob = Ridge(alpha=1e-3).fit(train_obs, target)
    models = {r: (Ridge(alpha=1e-3).fit(train_obs[km.labels_ == r], target[km.labels_ == r])
                  if (km.labels_ == r).sum() >= 50 else glob) for r in range(k)}
    return Piecewise(policy, layer, km, live, models), km.labels_


def fly(task, ctrl, seeds, conditions=None):
    """Fly the piecewise controller instead of the network. conditions: list of fires_when per
    regime (pick the first that holds) instead of the network's own on/off pattern."""
    rets = []
    for s in seeds:
        env = task.make_env()
        o, _ = env.reset(seed=int(s))
        total, done = 0.0, False
        while not done:
            x = np.asarray(o, dtype=np.float32)[None]
            if conditions:
                vals = variable_values(x, task.variables)
                lab = next((i for i, c in enumerate(conditions) if c and eval_condition(c, vals)[0]), 0)
                lab = np.array([lab])
            else:
                lab = ctrl.assign(x)
            a = ctrl.action(x, lab)[0]
            a = int(a) if ctrl.policy.discrete else a.astype(np.float32)
            o, r, term, trunc, _ = env.step(a)
            total += float(r)
            done = term or trunc
        env.close()
        rets.append(total)
    return float(np.mean(rets))


def regimes(runner, train_obs, val_obs, layer, ks, seeds):
    task, policy = runner.task, runner.base
    net = runner.stats(seeds)["mean_return"]
    rows = []
    for k in ks:
        ctrl, labels = fit_regimes(policy, train_obs, layer, k)
        rows.append({"k": k, "flown_return": round(fly(task, ctrl, seeds), 1)})
        rows[-1]["share_of_network"] = round(rows[-1]["flown_return"] / net, 3)
    best = max(rows, key=lambda r: r["flown_return"])
    ctrl, labels = fit_regimes(policy, train_obs, layer, best["k"])
    va_lab = ctrl.assign(val_obs)
    desc = []
    for r in range(best["k"]):
        cond, _ = fit_conjunction(labels == r, train_obs, task.variables)
        m = mcc(eval_condition(cond, variable_values(val_obs, task.variables)), va_lab == r) if cond else 0.0
        desc.append({"regime": r, "share": round(float(np.mean(labels == r)), 3), "fires_when": cond, "val_mcc": round(m, 3)})
    by_cond = fly(task, ctrl, seeds, [d["fires_when"] for d in desc])
    return {"network_return": round(net, 1), "sweep": rows, "best_k": best["k"], "regimes": desc,
            "flown_by_conditions": round(by_cond, 1), "share_by_conditions": round(by_cond / net, 3)}
