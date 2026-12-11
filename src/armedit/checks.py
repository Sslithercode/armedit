"""Rule checks. Each returns numbers plus pass/fail against the thresholds (thresholds.yaml).

neuron / multi_job rule:
    activation  fires_when predicts firing on val states (MCC)
    condition   rollouts with the unit off ONLY where matters_when (default fires_when) holds must
                cause most of the full damage; off only where it doesn't hold, little
    behavioral  off everywhere drops return enough, p < max_p
tonic rule:
    behavioral, plus replacement: overwrite the unit with its strength formula in rollouts;
    it must recover most of the damage that switching it off causes
group rule:
    joint drop vs sum of single drops (redundancy), p < max_p
"""

from importlib import resources
from pathlib import Path

import numpy as np
import yaml

from .analysis import forward
from .conditions import eval_condition, mcc, variable_values
from .rollouts import paired_p

DEFAULTS = Path(__file__).with_name("thresholds.yaml")   # same file as the packaged resource, for copying



def thresholds(run_dir=None):
    t = yaml.safe_load(resources.files("armedit").joinpath("thresholds.yaml").read_text(encoding="utf-8"))
    if run_dir is not None and (Path(run_dir) / "thresholds.yaml").exists():
        t.update(yaml.safe_load((Path(run_dir) / "thresholds.yaml").read_text()))
    return t


def zero(layer, units, **cond):
    return [{"layer": layer, "op": "zero", "units": [int(u) for u in units], **cond}]


def check_unit_rule(runner, layer, j, val_obs, seeds, T, fires_when=None, matters_when=None,
                    strength=None, threshold=None, tonic=False):
    task, policy = runner.task, runner.base
    res, failed = {}, []
    base = runner.stats(seeds)
    off = runner.stats(seeds, zero(layer, [j]))
    drop = base["mean_return"] - off["mean_return"]
    p = paired_p(base["returns"], off["returns"])
    res["behavioral"] = {"baseline": round(base["mean_return"], 1), "off": round(off["mean_return"], 1),
                         "drop": round(drop, 1), "drop_frac": round(drop / abs(base["mean_return"]), 3), "p": p,
                         "off_outcomes": {k: v for k, v in off.items() if k.startswith("outcome_")}}
    if not (drop >= T["min_drop_frac"] * abs(base["mean_return"]) and p < T["max_p"]):
        failed.append("behavioral")
    _, acts, _ = forward(policy, val_obs)
    a = acts[layer][:, j]
    if threshold is None:
        pos = a[a > 0]
        threshold = 0.5 * float(pos.mean()) if len(pos) else 0.0
    fires = a > threshold
    res["fires_frac_val"] = round(float(fires.mean()), 3)
    if tonic:
        if not strength:
            raise ValueError("a tonic rule needs a strength formula")
        rep = runner.stats(seeds, [{"layer": layer, "op": "formula", "units": [int(j)], "formula": strength}])
        gap = base["mean_return"] - off["mean_return"]
        rec = (rep["mean_return"] - off["mean_return"]) / gap if gap > 0 else 0.0
        res["replacement"] = {"replaced": round(rep["mean_return"], 1), "recovery": round(float(rec), 3)}
        if rec < T["replacement_recovery"]:
            failed.append("replacement")
    else:
        if not fires_when:
            raise ValueError("a neuron rule needs fires_when")
        vals = variable_values(val_obs, task.variables)
        m = mcc(eval_condition(fires_when, vals), fires)
        res["activation"] = {"mcc": round(m, 3)}
        if m < T["activation_mcc"]:
            failed.append("activation_mcc")
        cond = matters_when or fires_when
        t = runner.stats(seeds, zero(layer, [j], when=cond))
        f = runner.stats(seeds, zero(layer, [j], unless=cond))
        denom = drop if abs(drop) > 1e-9 else 1e-9
        ts, fs = (base["mean_return"] - t["mean_return"]) / denom, (base["mean_return"] - f["mean_return"]) / denom
        res["condition"] = {"tested": cond, "true_share": round(float(ts), 3), "false_share": round(float(fs), 3),
                            "steps_condition_true": round(t["intervened_frac"], 3)}
        if not (ts >= T["condition_true_share"] and fs <= T["condition_false_share"]):
            failed.append("condition")
    return {"passed": not failed, "failed": failed, **res}


def check_group(runner, layer, members, seeds, T):
    base = runner.stats(seeds)
    singles = runner.many(seeds, [zero(layer, [m]) for m in members])
    joint = runner.stats(seeds, zero(layer, members))
    d = lambda s: base["mean_return"] - s["mean_return"]
    sum_pos = sum(max(d(s), 0) for s in singles)
    jd = d(joint)
    p = paired_p(base["returns"], joint["returns"])
    ratio = jd / sum_pos if sum_pos > 1e-9 else float("inf")
    ok = jd >= T["min_drop_frac"] * abs(base["mean_return"]) and ratio >= T["group_superadditive"] and p < T["max_p"]
    return {"passed": bool(ok), "joint_drop": round(jd, 1), "sum_single_drops": round(sum_pos, 1),
            "superadditive_ratio": None if ratio == float("inf") else round(ratio, 2), "p": p,
            "singles": {f"n{m}": round(d(s), 1) for m, s in zip(members, singles)}}
