"""Conditions and formulas over named variables.

Condition syntax: comparisons `name op number` (op: < <= > >= ==) joined by `and` / `or`,
parentheses allowed; `and` binds tighter than `or`.
    "holding == 1 and block_is_red == 1"
    "(grip_block_dist < 0.03 and holding == 0) or (holding == 1 and grip_z > 0.12)"
Formula syntax (tonic strength): arithmetic over variable names, plus max/min/abs.
    "max(0, 2.10 - 9.51*grip_z + 0.83*holding)"
"""

import re
from functools import lru_cache

import numpy as np

_CMP = re.compile(r"([A-Za-z_]\w*)\s*(<=|>=|==|<|>)\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)")


@lru_cache(maxsize=4096)
def _compile_condition(expr):
    py = _CMP.sub(r"(\1 \2 \3)", expr)
    py = re.sub(r"\band\b", "&", py)
    py = re.sub(r"\bor\b", "|", py)
    return compile(py, "<condition>", "eval")


def check_condition(expr, names):
    """Refuse anything that isn't a condition over `names` (comparisons `name op number` joined by and / or, with
    parentheses): ValueError naming the problem and the known names. Nothing is evaluated."""
    names = list(names)
    unknown = [m.group(1) for m in _CMP.finditer(expr) if m.group(1) not in names]
    if unknown:
        raise ValueError(f"unknown variable(s) {unknown} in condition {expr!r}; variables: {', '.join(names)}")
    rest = re.sub(r"\b(and|or)\b|[()\s]", "", _CMP.sub("", expr))
    if rest or not _CMP.search(expr):
        raise ValueError(f"{expr!r} is not a variable or a condition (`name op number` joined by and / or, e.g. "
                         f"\"carry_red == 1 and grip_to_left_bin < 0.08\"); variables: {', '.join(names)}")
    try:                                   # well-formed: a dry run on one row of zeros (no builtins)
        eval_condition(expr, {n: np.zeros(1) for n in names})
    except Exception as ex:
        raise ValueError(f"{expr!r} is not a well-formed condition ({type(ex).__name__}: {ex}); conditions are "
                         f"`name op number` joined by and / or, with parentheses") from None


def eval_condition(expr, values):
    out = eval(_compile_condition(expr), {"__builtins__": {}}, values)
    n = len(next(iter(values.values())))
    return np.broadcast_to(np.asarray(out, dtype=bool), (n,)).copy()


@lru_cache(maxsize=4096)
def _compile_formula(expr):
    return compile(expr, "<formula>", "eval")


def eval_formula(expr, values):
    env = {"__builtins__": {}, "max": np.maximum, "min": np.minimum, "abs": np.abs}
    out = eval(_compile_formula(expr), env, values)
    n = len(next(iter(values.values())))
    return np.broadcast_to(np.asarray(out, dtype=np.float64), (n,)).copy()


def variable_values(obs, variables):
    obs = np.atleast_2d(obs)
    return {n: np.asarray(fn(obs)) for n, (fn, _) in variables.items()}


def variable_matrix(obs, variables):
    return np.column_stack([np.asarray(fn(np.atleast_2d(obs)), dtype=float) for fn, _ in variables.values()])


def f1(pred, truth):
    tp = np.sum(pred & truth)
    return float(2 * tp / max(pred.sum() + truth.sum(), 1))


def mcc(pred, truth):
    """Matthews correlation: 0 for a constant guess, so base rate can't inflate it (F1 can)."""
    tp = float(np.sum(pred & truth)); tn = float(np.sum(~pred & ~truth))
    fp = float(np.sum(pred & ~truth)); fn = float(np.sum(~pred & truth))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else 0.0


def candidate_clauses(obs, variables, n_quantiles=19):
    vals = variable_values(obs, variables)
    out = []
    for v, (_, kind) in variables.items():
        if kind == "binary":
            out += [f"{v} == 0", f"{v} == 1"]
            continue
        for q in np.linspace(0.05, 0.95, n_quantiles):
            t = round(float(np.quantile(vals[v], q)), 3)
            out += [f"{v} < {t}", f"{v} > {t}"]
    return list(dict.fromkeys(out))


def fit_conjunction(target, obs, variables, max_terms=3, min_gain=0.01):
    """Greedy: add the clause that most improves MCC against `target` (bool array)."""
    vals = variable_values(obs, variables)
    cache = {c: eval_condition(c, vals) for c in candidate_clauses(obs, variables)}
    chosen, mask, best = [], np.ones(len(obs), bool), 0.0
    for _ in range(max_terms):
        score, c = max((mcc(mask & m, target), c) for c, m in cache.items() if c not in chosen)
        if score <= best + min_gain:
            break
        chosen.append(c)
        mask &= cache[c]
        best = score
    return " and ".join(chosen), best
