"""Interventions as JSON specs, so any experiment can be described on the command line, cached
by its exact content, and replayed in worker processes.

An intervention is a list of ops. Each op:
    {"layer": "L2", "op": "zero",    "units": [30]}                 switch units off (ReLU "off" = 0)
    {"layer": "L2", "op": "set",     "units": [30], "value": 1.5}   clamp to a value
    {"layer": "L2", "op": "scale",   "units": [30], "factor": 0.5}  scale activations
    {"layer": "L2", "op": "formula", "units": [87], "formula": "max(0, 2.1 - 9.5*grip_z)"}  replace by a formula over variables
    {"layer": "L2", "op": "remove",  "vector": [...], "mean": [...]}  remove a direction (mean-ablate along it)
    {"layer": "L2", "op": "shift",   "vector": [...], "amount": 1.0, "gate": null, "gate_norm": null}
                                                                    add amount * vector (times unit `gate`'s activity
                                                                    / gate_norm if a gate is given): the same shift as
                                                                    the `shift` edit op. `armedit run` also accepts {"file": ...},
                                                                    {"name or nK": coef} vectors and named gates; a gate
                                                                    "U.<name>" (a unit added by an add_unit op in the run)
                                                                    becomes [[index, sign], ...] (resolve_unit_gates)
Optional on any op:
    "when": "<condition>"     apply only on states where the condition holds
    "unless": "<condition>"   apply only where it does not hold
"""

import json

import numpy as np
import torch

from .conditions import eval_condition, eval_formula, variable_values
from .edit import effective_amount


def key(spec):
    return json.dumps(spec or [], sort_keys=True, separators=(",", ":"))


def zero(layer, units):
    return [{"layer": layer, "op": "zero", "units": [int(u) for u in units]}]


def compile_spec(spec, variables):
    """Returns a list of fns (layer_name, tensor, obs_np) -> tensor for MLPPolicy.interventions."""
    fns = []
    for op in spec or []:
        fns.append(_compile_op(op, variables))
    return fns


def _mask(op, obs, variables, n):
    if "when" not in op and "unless" not in op:
        return None
    if obs is None:
        raise ValueError("conditional intervention needs obs")
    vals = variable_values(obs, variables)
    m = np.ones(n, bool)
    if "when" in op:
        m &= eval_condition(op["when"], vals)
    if "unless" in op:
        m &= ~eval_condition(op["unless"], vals)
    return torch.as_tensor(m)


def _compile_op(op, variables):
    layer, kind = op["layer"], op["op"]
    units = torch.as_tensor(op.get("units", []), dtype=torch.long)
    vec = torch.as_tensor(op["vector"], dtype=torch.float32) if "vector" in op else None
    mean = torch.as_tensor(op["mean"], dtype=torch.float32) if "mean" in op else None

    def new_values(a, obs):
        b = a.clone()
        if kind == "zero":
            b[:, units] = 0.0
        elif kind == "set":
            b[:, units] = float(op["value"])
        elif kind == "scale":
            b[:, units] = b[:, units] * float(op["factor"])
        elif kind == "formula":
            v = torch.as_tensor(eval_formula(op["formula"], variable_values(obs, variables)), dtype=torch.float32)
            b[:, units] = v[:, None].expand(-1, len(units))
        elif kind == "remove":
            u = vec / vec.norm()
            mu = mean if mean is not None else torch.zeros_like(u)
            b = b - ((b - mu) @ u)[:, None] * u[None, :]
        elif kind == "shift":
            amt = effective_amount(op)
            if op.get("gate") is not None:
                gate = op["gate"]
                if isinstance(gate, (list, tuple)):         # [[index, sign], ...]: an added unit (resolve_unit_gates)
                    ga = sum(float(sg) * a[:, int(i):int(i) + 1] for i, sg in gate)
                else:
                    g = int(gate)
                    ga = a[:, g:g + 1]
                b = b + amt * ga * vec[None, :]
            else:
                b = b + amt * vec[None, :]
        else:
            raise ValueError(f"unknown op {kind}")
        return b

    def fn(name, a, obs):
        if name != layer:
            return a
        b = new_values(a, obs)
        m = _mask(op, obs, variables, a.shape[0])
        if m is None:
            return b
        return torch.where(m[:, None], b, a)
    return fn
