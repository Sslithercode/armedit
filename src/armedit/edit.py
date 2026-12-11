"""Weight edits: logged and exactly reversible.

Layers are named by the activations they produce: "input" (the raw observation), "L1", "L2", ...
An edit on layer L changes the weights that READ L (for scale/shift) or that PRODUCE L (for bias).

Edit ops (a list of dicts), applied in order:
  Scale (how strongly a unit pushes):
    {"op": "scale_out", "layer": "L2", "unit": 195, "output": 2, "scale": 0.6}
        multiply the weight from `unit` into the next layer's row `output` (an action, for the last
        hidden layer): its push on that output only, not when it fires.
    {"op": "scale_unit", "layer": "L2", "unit": 30, "scale": 0.9}
        multiply all of the unit's outgoing weights (its whole effect).
  Shift (move a quantity: what the next layer sees from layer L):
    {"op": "shift", "layer": "input" | "L1" | ..., "vector": [...] or {"name or index": coef, ...},
     "amount": 1.0, "gate": null | "name, index or U.<name>", "gate_norm": null | g}
        the next layer reads L as if L's activity were (activity + amount * vector). Exact: it adds
        amount * W @ vector to the next layer's bias. With "gate": u, the shift is multiplied by unit u's
        own activity in L (for a 0/1 input, the shift happens only when it is 1): it adds
        amount * W @ vector to W's column u instead. The gate may be "U.<name>", a unit added by an add_unit op
        earlier in the same op list (a step unit: +delta on its first half's column, -delta on its second's). "vector" may also be {"file": "<probe direction file>"}.
        "gate_norm": g (> 0, gated shifts only) divides the amount by g. Set g to the gate's typical
        activity when it is on (`sensitivity --op shift --gate U` does), so that `amount` is in the
        vector's own units (e.g. the probed variable's units) while the gate is on, whatever the gate's
        scale: the effective shift is (amount / g) * gate activity * vector.
  Bias (when a unit fires):
    {"op": "bias", "layer": "L2", "unit": 30, "delta": -0.2}
        add delta to the unit's pre-activation (it fires more or less, and in different states).
  Add a unit (a NEW neuron, for a behavior the policy has never shown; detector = when, action = what):
    {"op": "add_unit", "layer": "L1", "name": "lift_mid",
     "detector": {"terms": {"<unit of the layer below>": w, ...}, "bias": b,
                  "shape": "step" | "ramp", "sharpness": k, "gate": null | "<0/1 unit of the layer below>",
                  "gate_strength": null | M},
     "action": {"push": {"<output>": coef, ...}} | {"shift": {"vector": [...] | {"file": ...} | {"nK": coef}}},
     "amount": a}
        "The layer below" is the raw input for L1 (index; resolve_ops turns INPUTS names into indices) and
        L(n-1) for Ln ("nK", an index, or "U.<name>" for a unit added by an earlier add_unit op or an accepted
        edit). The detector computes z = terms . below + bias; with a gate, z += M * (gate - 1), so the unit
        is off whenever the gate is 0 (M = gate_strength, default 1e3 * (1 + sum|w| + |b|); the gate must be
        exactly 1 when on: a raw 0/1 input or a step U.<name> unit).
        shape "ramp": one new unit, activity s = relu(z) ("sharpness" is not used).
        shape "step" (default; needs "sharpness" k): two new units relu(k z) and relu(k z - 1); every
        weight reading them uses +1 and -1, so the effective activity is s = clip(k z, 0, 1).
        action "push" (the new unit must be in the LAST hidden layer): its weights onto the raw outputs are
        amount * push, so the outputs change by amount * s * push.
        action "shift": the vector is a direction of the SAME layer as the new unit (e.g. a probe direction
        card made at that layer); the next layer reads the new unit with weights amount * W_next @ vector,
        so while s is on it reads the layer as if its activity were activity + amount * s * vector (the
        gated-shift math with the new unit as the gate). A vector of another layer is refused.
        The producing Linear grows by the new rows and the reading Linear by the new columns; old weights
        are copied exactly and new units are appended at the end, so existing unit indices don't change.
        Where s = 0 nothing downstream changes: the new columns are multiplied by 0.
  Flip a 0/1 input (swap or invert what it means):
    {"op": "flip_input", "input": i, "amount": a}
        the first layer reads input i as x + a (1 - 2x): a = 0 changes nothing, a = 1 reads 1 - x (0 and 1
        swapped). With w = W1[:, i] before the op: W1[:, i] <- (1 - 2a) w, b1 <- b1 + a w. `input` is an index
        (resolve_ops turns INPUTS names into indices and refuses inputs that are not 0/1 in the state bank);
        a must lie in [0, 1]. The log keeps w and b1 as they were, and undo writes them back (bit for bit).

Clamps: scale within [S_MIN, S_MAX]; scale ops touch at most K_MAX distinct units. Shift, bias, add_unit and
flip_input sizes are not clamped here: their safe size depends on the task, so dose curves (`sensitivity`) and
the checks in plan-check / edit-check decide it. `undo` restores every op exactly, including the original
shapes after add_unit (`identical` compares shapes, values and the added-unit names).
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

S_MIN, S_MAX, K_MAX = 0.25, 1.5, 8


def _k_reading(policy, layer):
    """Index into policy.layers of the Linear that reads `layer`'s activity."""
    return 0 if layer == "input" else policy.hidden_names.index(layer) + 1


def _k_producing(policy, layer):
    """Index of the Linear that produces `layer`'s pre-activation."""
    return policy.hidden_names.index(layer)


# ---------------------------------------------------------------- added units (add_unit)

def added_units(policy):
    """{layer: {name: {"units": [...], "signs": [...], "shape": ...}}}: units appended by add_unit."""
    if getattr(policy, "added_units", None) is None:
        policy.added_units = {}
    return policy.added_units


def layer_below(policy, layer):
    i = policy.hidden_names.index(layer)
    return "input" if i == 0 else policy.hidden_names[i - 1]


def width(policy, layer):
    return policy.layers[_k_reading(policy, layer)].in_features


def base_width(policy, layer):
    """The layer's width without the units add_unit appended."""
    return width(policy, layer) - sum(len(v["units"]) for v in added_units(policy).get(layer, {}).values())


def find_added(policy, name):
    """(layer, record) of the added unit `name` (with or without the "U." prefix), or (None, None)."""
    name = name[2:] if str(name).startswith("U.") else name
    for L, d in added_units(policy).items():
        if name in d:
            return L, d[name]
    return None, None


def ref(policy, layer, key):
    """A unit of `layer` named in an op -> [(index, sign), ...]. Accepts an index, "nK" or "U.<name>" (an added
    unit: a step unit is its two halves, +1 and -1). Input names are turned into indices by resolve_ops."""
    if isinstance(key, (int, np.integer)):
        out = [(int(key), 1.0)]
    else:
        key = str(key)
        if key.lstrip("-").isdigit():
            out = [(int(key), 1.0)]
        elif key.startswith("n") and key[1:].isdigit():
            out = [(int(key[1:]), 1.0)]
        elif key.startswith("U."):
            u = added_units(policy).get(layer, {}).get(key[2:])
            if u is None:
                L, _ = find_added(policy, key)
                where = f" (it is in {L}: a detector reads only the layer just below its own)" if L else ""
                raise ValueError(f"no added unit {key!r} in {layer}{where}; added in {layer}: "
                                 f"{['U.' + n for n in added_units(policy).get(layer, {})]}")
            out = [(int(i), float(s)) for i, s in zip(u["units"], u["signs"])]
        else:
            raise ValueError(f"unknown unit {key!r} on layer {layer} (use an index, nK, U.<name>, or an input name "
                             f"through resolve_ops)")
    n = width(policy, layer)
    for i, _ in out:
        if not 0 <= i < n:
            raise ValueError(f"unit {key!r} is outside {layer} ({n} units)")
    return out


def unit_activity(policy, acts, name):
    """Effective activity s of an added unit from forward() activations: clip(k z, 0, 1) for a step unit
    (its two halves, +1 and -1), relu(z) for a ramp."""
    L, u = find_added(policy, name)
    if u is None:
        raise ValueError(f"no added unit {name!r}")
    a = acts[L]
    return sum(s * a[:, i] for i, s in zip(u["units"], u["signs"]))


def at_base(path, base=None):
    """A stored file path: relative paths are read from `base` when given (the workspace root), else from the
    current folder."""
    p = Path(path)
    return p if base is None or p.is_absolute() else Path(base) / p


def _layer_vector(policy, layer, v, what="shift vector", base=None):
    """A direction of `layer` as a dense array over its current units: list, {index/nK/U.name: coef} or
    {"file": ...} (relative to `base`, see at_base). A vector over the layer's original units (before add_unit)
    is padded with zeros."""
    n, n0 = width(policy, layer), base_width(policy, layer)
    if isinstance(v, dict) and "file" in v:
        spec = json.loads(at_base(v["file"], base).read_text())
        if isinstance(spec, dict) and spec.get("layer") not in (None, layer):
            raise ValueError(f"the {what} comes from layer {spec['layer']!r} ({v['file']}), not {layer}: it must be a "
                             f"direction of {layer} itself (probe the quantity with --layer {layer})"
                             + ("; an input-layer direction can't be gated by a hidden unit" if spec["layer"] == "input" else ""))
        v = spec["vector"] if isinstance(spec, dict) else spec
    if isinstance(v, dict):
        out = np.zeros(n)
        for key, c in v.items():
            for i, s in ref(policy, layer, key):
                out[i] += s * float(c)
        return out
    v = np.asarray(v, dtype=float)
    if v.ndim == 1 and len(v) == n0 and n0 != n:
        v = np.concatenate([v, np.zeros(n - n0)])
    if v.shape != (n,):
        raise ValueError(f"the {what} for {layer} has {v.size} entries, the layer has {n}"
                         + (f" ({n0} before added units)" if n0 != n else "")
                         + f": it must be a direction of {layer} itself (e.g. a probe direction card made with "
                           f"--layer {layer}); input-layer directions can't be gated by a hidden unit, so probe "
                           f"the quantity at L1 instead")
    return v


def dense_vector(policy, op, base=None):
    """The op's vector as a dense array over the layer's units (accepts list, {index: coef}, or file)."""
    return _layer_vector(policy, op["layer"], op["vector"], base=base)


def unit_action(policy, op):
    """(kind, dense vector) of an add_unit op's action, before `amount`: "push" over the outputs, or "shift"
    over the new unit's own layer (its units before this op appends any)."""
    act = op.get("action") or {}
    if len([k for k in ("push", "shift") if k in act]) != 1:
        raise ValueError("add_unit needs exactly one action: {\"push\": {output: coef}} or {\"shift\": {\"vector\": ...}}")
    if "push" in act:
        if op["layer"] != policy.hidden_names[-1]:
            raise ValueError(f"a push action writes onto the outputs, so the new unit must be in the last hidden layer "
                             f"({policy.hidden_names[-1]}), not {op['layer']}; in earlier layers use a shift action")
        n = policy.layers[-1].out_features
        out = np.zeros(n)
        for key, c in act["push"].items():
            if isinstance(key, str) and not key.lstrip("-").isdigit():
                raise ValueError(f"push output {key!r}: use an index here (resolve_ops turns ACTIONS names into indices)")
            i = int(key)
            if not 0 <= i < n:
                raise ValueError(f"push output {key!r} is outside the {n} outputs")
            out[i] += float(c)
        return "push", out
    sh = act["shift"]
    v = sh.get("vector") if isinstance(sh, dict) and ("vector" in sh) else sh
    return "shift", _layer_vector(policy, op["layer"], v, "add_unit shift vector")


def detector_row(policy, op):
    """(weights over the layer below, bias, gate_strength) of an add_unit op's z (before sharpness)."""
    det = op.get("detector") or {}
    below = layer_below(policy, op["layer"])
    row = np.zeros(width(policy, below))
    for key, w in (det.get("terms") or {}).items():
        for i, s in ref(policy, below, key):
            row[i] += s * float(w)
    b = float(det.get("bias", 0.0))
    M = None
    if det.get("gate") is not None:
        M = det.get("gate_strength")
        M = float(M) if M is not None else 1e3 * (1.0 + float(np.abs(row).sum()) + abs(b))
        for i, s in ref(policy, below, det["gate"]):
            row[i] += s * M
        b -= M
    return row, b, M


def _grow(lin, rows=None, biases=None, cols=None):
    """Append rows (new outputs, with biases) or columns (new inputs) to a Linear, copying the old weights."""
    W = lin.weight.data
    if rows is not None:
        lin.weight = nn.Parameter(torch.cat([W, torch.as_tensor(rows, dtype=W.dtype)], 0),
                                  requires_grad=lin.weight.requires_grad)
        lin.bias = nn.Parameter(torch.cat([lin.bias.data, torch.as_tensor(biases, dtype=W.dtype)]),
                                requires_grad=lin.bias.requires_grad)
        lin.out_features = lin.weight.shape[0]
    if cols is not None:
        lin.weight = nn.Parameter(torch.cat([W, torch.as_tensor(cols, dtype=W.dtype)], 1),
                                  requires_grad=lin.weight.requires_grad)
        lin.in_features = lin.weight.shape[1]


def _shrink(lin, rows=None, cols=None):
    if rows is not None:
        lin.weight = nn.Parameter(lin.weight.data[:rows].clone(), requires_grad=lin.weight.requires_grad)
        lin.bias = nn.Parameter(lin.bias.data[:rows].clone(), requires_grad=lin.bias.requires_grad)
        lin.out_features = rows
    if cols is not None:
        lin.weight = nn.Parameter(lin.weight.data[:, :cols].clone(), requires_grad=lin.weight.requires_grad)
        lin.in_features = cols


def _add_unit(edited, o):
    layer, name = o.get("layer"), o.get("name")
    if layer not in edited.hidden_names:
        raise ValueError(f"add_unit layer must be a hidden layer {edited.hidden_names}, got {layer!r}")
    if not name or not isinstance(name, str) or name.startswith("U."):
        raise ValueError("add_unit needs a \"name\" (without the U. prefix)")
    if find_added(edited, name)[1] is not None:
        raise ValueError(f"an added unit named {name!r} already exists")
    det = o.get("detector") or {}
    shape = det.get("shape", "step")
    if shape not in ("step", "ramp"):
        raise ValueError(f"detector shape must be step or ramp, got {shape!r}")
    row, b, M = detector_row(edited, o)
    kind, vec = unit_action(edited, o)
    amt = float(o.get("amount", 1.0))
    kp = _k_producing(edited, layer)
    lin_p, lin_r = edited.layers[kp], edited.layers[kp + 1]
    if kind == "push":
        col = amt * vec
    else:
        col = amt * (lin_r.weight.data.double().numpy() @ vec)
    if shape == "step":
        if det.get("sharpness") is None:
            raise ValueError("a step detector needs \"sharpness\" k: s = clip(k z, 0, 1) is fully on once z >= 1/k "
                             "(e.g. k = 100 for a condition in metres switches on over 1 cm)")
        k = float(det["sharpness"])
        if not k > 0:
            raise ValueError(f"sharpness must be > 0, got {k}")
        rows, biases, cols, signs = [k * row, k * row], [k * b, k * b - 1.0], [col, -col], [1.0, -1.0]
    else:
        rows, biases, cols, signs = [row], [b], [col], [1.0]
    r0, c0 = lin_p.out_features, lin_r.in_features
    _grow(lin_p, rows=np.stack(rows), biases=np.asarray(biases))
    _grow(lin_r, cols=np.stack(cols, 1))
    units = list(range(r0, r0 + len(rows)))
    added_units(edited).setdefault(layer, {})[name] = {"units": units, "signs": signs, "shape": shape}
    return {"restore": [{"k": kp, "kind": "grow_rows", "rows_before": r0},
                        {"k": kp + 1, "kind": "grow_cols", "cols_before": c0},
                        {"kind": "unname", "layer": layer, "name": name}],
            "appended": {"layer": layer, "name": name, "units": units, "signs": signs, "shape": shape,
                         "producing_linear": kp, "reading_linear": kp + 1},
            "gate_strength": M, "action_kind": kind, "action_norm": float(np.linalg.norm(vec))}


def effective_amount(op):
    """amount / gate_norm (gate_norm only applies to gated shifts; absent = 1)."""
    amt = float(op.get("amount", 1.0))
    g = op.get("gate_norm")
    if g is None or op.get("gate") is None:
        return amt
    g = float(g)
    if not g > 0:
        raise ValueError(f"gate_norm must be a positive number, got {op.get('gate_norm')!r}")
    return amt / g


def _flip_input(edited, o):
    """W1[:, i] <- (1 - 2a) w, b1 <- b1 + a w (w = the column before). Returns the restore entries: the column and
    the biases as they were (undo writes them back; subtracting would leave float rounding)."""
    i = o.get("input")
    if isinstance(i, str) and i.lstrip("-").isdigit():
        i = int(i)
    if not isinstance(i, (int, np.integer)) or isinstance(i, bool):
        raise ValueError(f"flip_input input {i!r}: use an index here (resolve_ops turns INPUTS names into indices)")
    lin = edited.layers[0]
    if not 0 <= int(i) < lin.in_features:
        raise ValueError(f"flip_input input {i} is outside the {lin.in_features} inputs")
    a = float(o.get("amount", 1.0))
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"flip_input amount must lie in [0, 1] (0 = no change, 1 = reads 1 - x), got {a}")
    i = int(i)
    W, b = lin.weight.data, lin.bias.data
    restore = [{"k": 0, "kind": "col", "col": i, "before": W[:, i].tolist()},
               {"k": 0, "kind": "bias", "before": b.tolist()}]
    if a != 0.0:
        w = W[:, i].clone()
        W[:, i] = (1.0 - 2.0 * a) * w
        b += a * w
    return restore


def apply(policy, ops):
    """Returns (edited copy, log). The log holds every overwritten tensor slice, for exact undo."""
    ops = ops or []
    scaled = {(o["layer"], o["unit"]) for o in ops if o["op"] in ("scale_out", "scale_unit")}
    if len(scaled) > K_MAX:
        raise ValueError(f"scale ops touch more than {K_MAX} units")
    edited = copy.deepcopy(policy)
    edited.added_units = copy.deepcopy(added_units(policy))
    log = []
    for o in ops:
        entry = dict(o)
        if o["op"] in ("scale_out", "scale_unit"):
            s = float(np.clip(o["scale"], S_MIN, S_MAX))
            k = _k_reading(edited, o["layer"])
            W = edited.layers[k].weight.data
            entry["scale"] = s
            entry["restore"] = [{"k": k, "kind": "col", "col": int(o["unit"]), "before": W[:, o["unit"]].tolist()}]
            if o["op"] == "scale_out":
                W[o["output"], o["unit"]] *= s
            else:
                W[:, o["unit"]] *= s
        elif o["op"] == "shift":
            k = _k_reading(edited, o["layer"])
            lin = edited.layers[k]
            v = torch.as_tensor(dense_vector(edited, o), dtype=lin.weight.dtype)
            delta = effective_amount(o) * (lin.weight.data @ v)
            if o.get("gate") is None:
                entry["restore"] = [{"k": k, "kind": "bias", "before": lin.bias.data.tolist()}]
                lin.bias.data += delta
            else:
                # the gate: an index, or "U.<name>" (a unit added earlier in this op list; a step unit is two
                # columns read with +1 and -1, so the shift follows its effective activity s)
                gates = ref(edited, o["layer"], o["gate"])
                entry["restore"] = [{"k": k, "kind": "col", "col": g, "before": lin.weight.data[:, g].tolist()}
                                    for g, _ in gates]
                for g, sg in gates:
                    lin.weight.data[:, g] += delta if sg == 1.0 else sg * delta
            entry["vector_norm"] = float(v.norm())
            entry.pop("vector", None)          # keep logs small; the op that made it is in plan.yaml
        elif o["op"] == "bias":
            k = _k_producing(edited, o["layer"])
            b = edited.layers[k].bias.data
            entry["restore"] = [{"k": k, "kind": "bias", "before": b.tolist()}]
            b[int(o["unit"])] += float(o["delta"])
        elif o["op"] == "add_unit":
            entry.update(_add_unit(edited, o))
            act = entry.get("action") or {}
            if isinstance(act.get("shift"), dict) and isinstance(act["shift"].get("vector"), list):
                entry["action"] = {"shift": {"vector": "(inlined; norm in action_norm)"}}   # keep logs small
        elif o["op"] == "flip_input":
            entry["restore"] = _flip_input(edited, o)
        else:
            raise ValueError(f"unknown edit op {o['op']}")
        log.append(entry)
    return edited, log


def undo(policy, log):
    restored = copy.deepcopy(policy)
    restored.added_units = copy.deepcopy(added_units(policy))
    for e in reversed(log):
        if "restore" not in e:                 # logs written before the restore format
            k = restored.hidden_names.index(e["layer"]) + 1
            for r, w in zip(e["rows"], e["weights_before"]):
                restored.layers[k].weight.data[r, e["unit"]] = w
            continue
        for r in reversed(e["restore"]):
            if r["kind"] == "unname":
                added_units(restored).get(r["layer"], {}).pop(r["name"], None)
                if not added_units(restored).get(r["layer"]):
                    added_units(restored).pop(r["layer"], None)
                continue
            lin = restored.layers[r["k"]]
            if r["kind"] == "grow_rows":
                _shrink(lin, rows=r["rows_before"])
                continue
            if r["kind"] == "grow_cols":
                _shrink(lin, cols=r["cols_before"])
                continue
            t = torch.as_tensor(r["before"], dtype=lin.weight.dtype)
            if r["kind"] == "bias":
                lin.bias.data.copy_(t)
            else:
                lin.weight.data[:, r["col"]] = t
    return restored


def identical(a, b):
    """Same tensors bit for bit, same shapes, and the same added-unit names."""
    sa, sb = a.state_dict(), b.state_dict()
    if list(sa) != list(sb):
        return False
    if any(x.shape != y.shape or not torch.equal(x, y) for x, y in zip(sa.values(), sb.values())):
        return False
    return (getattr(a, "added_units", None) or {}) == (getattr(b, "added_units", None) or {})
