"""Reads the skill's cards, plans and edit records and turns them into what the dashboard shows."""
import re
from functools import lru_cache

import yaml

from dashboard import paths

_OP_NAMES = {"scale_out": "scale", "scale_unit": "scale", "scale": "scale", "shift": "shift",
             "bias": "bias", "add_unit": "add_unit", "flip_input": "flip"}
_VALUE_KEYS = {"scale": ("scale", "amount"), "shift": ("amount",), "bias": ("delta", "amount"),
               "add_unit": ("amount", "scale"), "flip": ("amount",)}
_POSITION = re.compile(r"(_d[xyz]|_[xyz])$")      # absolute positions / offsets, in metres


def _yaml(path, notes=None, required=True):
    """Parsed YAML mapping, or {} on failure. Failures are appended to `notes` (a missing file only
    when `required`) so the page can show them instead of silently showing less."""
    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d:
            return d
        err = "empty" if d in (None, {}) else "not a mapping"
    except FileNotFoundError:
        err = "missing"
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        err = f"unreadable ({type(e).__name__})"
    if notes is not None and (required or err != "missing"):
        notes.append(f"{path.name} is {err} ({path.parent.name}): what it holds is not shown.")
    return {}


def _adapter_model(adapter):
    """Basename of the adapter's MODEL path (the last string in `MODEL = ...`), read without importing it."""
    import ast
    try:
        tree = ast.parse(adapter.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODEL" for t in node.targets):
            strs = sorted((n.lineno, n.col_offset, n.value) for n in ast.walk(node.value)
                          if isinstance(n, ast.Constant) and isinstance(n.value, str))
            if strs:   # the last string in source order: ROOT / "models" / "x.pt" -> x.pt
                return strs[-1][2].replace("\\", "/").rsplit("/", 1)[-1] or None
    return None


def _network_name(info):
    """The network file name: the adapter's MODEL, else the agent run's network path, else None."""
    name = _adapter_model(info["adapter"])
    if name or not info.get("agent_run"):
        return name
    meta = _yaml(paths.AGENT_RUNS / str(info["agent_run"]) / "meta.yaml")
    net = meta.get("network") if isinstance(meta.get("network"), dict) else {}
    path = str(net.get("path") or "").replace("\\", "/")
    return path.rsplit("/", 1)[-1] or None


def _edit_summary(edir):
    """The edit-check verdict (edit_card.yaml `passed`: True/False, None when absent) and the request text."""
    card = _yaml(edir / "edit_card.yaml")
    passed = card.get("passed")
    req = _yaml(edir / "request.yaml") or (card.get("request") if isinstance(card.get("request"), dict) else {})
    return (passed if isinstance(passed, bool) else None), " ".join(str(req.get("request") or "").split())


def list_tasks():
    out = []
    for task, info in list(paths.TASKS.items()):
        edits = []
        for p in sorted((info["run"] / "groups").glob("*/edits/*/plan.yaml")):
            if not (p.parent / "policy_edited.pt").exists():
                continue
            passed, request = _edit_summary(p.parent)
            edits.append({"group": p.parents[2].name, "edit": p.parent.name, "path": str(p.parent),
                          "passed": passed, "request": request})
        out.append({"task": task, "label": info["label"], "env": info.get("env", task),
                    "agent_run": info.get("agent_run"), "network": _network_name(info), "edits": edits})
    return out


# ------------------------------------------------------------------ sliders

def _op_name(op):
    return _OP_NAMES.get(op.get("op"), op.get("op"))


def _op_card(op):
    """Card id an op belongs to: its `card`, or U.<name> for an add_unit op (the skill's new-unit card id)."""
    if op.get("card"):
        return op["card"]
    if op.get("op") == "add_unit" and op.get("name"):
        return f"U.{op['name']}"
    return None


def _op_value(op, name):
    for k in _VALUE_KEYS.get(name, ("amount",)):
        if k in op:
            return float(op[k])
    return 1.0 if name == "scale" else 0.0


def _curve_for(card, name):
    """(safe_range | None, tested values) of the card's measured curve for this op kind."""
    sens = card.get("sensitivity") or {}
    # a flip's safe interval counts down from 1 (safe_range_flipped): that is the band drawn on the slider
    flipped = name == "flip" and sens.get("op") == "flip_input" and sens.get("safe_range_flipped")
    pools = [sens] if sens.get("op") == ("flip_input" if name == "flip" else name) else []
    other = (sens.get("other_curves") or {}).get(name)
    if isinstance(other, dict):
        pools.append(other)
    for p in pools:
        sr = (flipped if p is sens and flipped else None) or p.get("safe_range")
        vals = [float(c["value"]) for c in (p.get("curve") or []) if isinstance(c, dict) and "value" in c]
        if sr or vals:
            return ([float(sr[0]), float(sr[1])] if sr else None), vals
    return None, []


def slider_spec(card, op):
    """The slider of one card. `op` is the plan op when the card is an edit handle, else None.
    `target` is ["op", i] for handles (filled in by the caller, which knows the index) or ["card", id]."""
    if op is not None:
        name, target = _op_name(op), None
        value = _op_value(op, name)
    else:
        name = "shift" if card.get("kind") == "direction" else "flip" if card.get("kind") == "input" else "scale"
        value, target = (1.0 if name == "scale" else 0.0), ["card", card.get("id")]
    safe, vals = _curve_for(card, name)
    if name == "flip":      # an input is flipped by an amount between none (0) and all the way (1)
        return {"target": target, "op": "flip", "min": 0.0, "max": 1.0, "value": value, "safe": safe,
                "unit_label": ""}
    if name == "scale" and op is None:
        lo, hi = 0.0, 1.5
    elif vals:
        lo, hi = min(vals), max(vals)
    elif safe:
        w = safe[1] - safe[0]      # 1.5x the safe range, centred on it
        lo, hi = safe[0] - 0.25 * w, safe[1] + 0.25 * w
    elif name == "scale":
        lo, hi = 0.0, max(1.5, value * 1.5)
    elif op is None and name == "shift":
        lo, hi = -0.02, 0.02
    else:
        lo, hi = -abs(value) * 2 or -1.0, abs(value) * 2 or 1.0
    lo, hi = min(lo, value), max(hi, value)
    if safe:
        lo, hi = min(lo, safe[0]), max(hi, safe[1])
    return {"target": target, "op": name, "min": lo, "max": hi, "value": value, "safe": safe,
            "unit_label": "x" if name == "scale" else ""}


# ------------------------------------------------------------------ cards

def _kind(card, added):
    k = card.get("kind")
    if k in ("direction", "input"):
        return k
    if k == "new_unit" or card.get("id") in added:
        return "new_unit"
    return "set" if k == "set" or len(card.get("units") or []) > 1 else "unit"


def _first_mech(card, key):
    for m in (card.get("mechanism") or {}).values():
        if isinstance(m, dict) and m.get(key):
            return str(m[key])
    return ""


def _test_set(card, members):
    held = card.get("held_out") or {}
    got = {m: ("passed" if held[m].get("passed") else "failed")
           for m in members if isinstance(held.get(m), dict) and "passed" in held[m]}
    if not got:
        return "not verified"
    return next(iter(got.values())) if len(got) == 1 else got


def _sort_key(card, handle_order):
    if card["is_edit_handle"]:
        return (0, handle_order[card["id"]], "", 0)
    nums = re.findall(r"\d+", card["id"])
    first = int(nums[0]) if nums else 0
    if card["kind"] in ("direction", "new_unit", "input"):
        return (1, 0, card["id"], 0)
    return (2, 0, card.get("layer") or "", first)


def _explanation(task, edit, plan, req):
    f = paths.EXPLANATIONS / task / f"{edit}.yaml"
    d = _yaml(f) if f.exists() else {}
    steps = [str(s) for s in (d.get("steps") or [])][:3]
    if not steps:   # no hand-written text: the request and the plan's own words
        steps = [str(req.get("request", "")), " ".join(str(plan.get("why", "")).split())]
    steps += [""] * (3 - len(steps))
    return {"steps": steps, "in_network": str(d.get("in_network", "")),
            "cards": {k: str(v) for k, v in (d.get("cards") or {}).items()},
            "fires_when": {k: str(v) for k, v in (d.get("fires_when") or {}).items()}}


def _member_text(member, v, cm_digits=2):
    name = member.replace("_", " ")
    if _POSITION.search(member):
        return f"{name} {v * 100:+.{cm_digits}f} cm"
    return f"{name} {v:+.3g}"


def _measured(task, edit_card, req):
    """The skill's edit-check result for every `change` member (effects_val: change vs the original policy
    on the task's validation episodes). `value` is the first member's."""
    eff = edit_card.get("effects_val") or {}
    members = [c.get("member") for c in (req.get("change") or []) if isinstance(c, dict)]
    members = [m for m in members if m in eff]
    if not members:
        return {"label": "", "value": None}
    from dashboard import sim   # lazy: loads the task only when there is something to label
    n = len(sim.val_seeds(task))
    parts = " · ".join(_member_text(m, float(eff[m])) for m in members)
    return {"label": f"measured by the skill's edit-check (change vs the original, {n} validation episodes): {parts}",
            "value": float(eff[members[0]])}


def _localize_only(card):
    """What a card located by the skill but never described can say: its switch-off effects that beat the null."""
    loc = card.get("localize") or {}
    hits = [_member_text(m, float(d["effect"]), 1) for m, d in loc.items()
            if isinstance(d, dict) and d.get("beats_null") is True and "effect" in d]
    if hits:
        return "Not described yet (only located). Switched off, it moved: " + ", ".join(hits)
    return "Not described yet (only located; no clear effect alone)"


@lru_cache(maxsize=None)
def _base_hash(adapter):
    from armedit.task import Task, policy_hash
    return policy_hash(Task(adapter).load_policy())


def load_edit(task, group, edit):
    info = paths.TASKS[task]
    root = info["run"] / "groups" / group
    edir = root / "edits" / edit
    notes = []
    plan = _yaml(edir / "plan.yaml", notes)
    edit_card = _yaml(edir / "edit_card.yaml", notes)
    req = _yaml(edir / "request.yaml", notes, required=False) or edit_card.get("request") or {}
    if not req:
        notes.append("No request found (request.yaml and edit_card.yaml have none): the request text is not shown.")
    ops = list(plan.get("ops") or [])
    handles = list(plan.get("cards") or [])
    if not (edir / "policy_edited.pt").exists():
        notes.append("policy_edited.pt is missing for this edit: the edited model cannot be run until it is rebuilt.")
    members = [c.get("member") for c in (req.get("change") or [])] + list(req.get("keep") or [])
    op_of = {}
    for i, o in enumerate(ops):
        cid = _op_card(o)
        if cid and cid not in op_of:
            op_of[cid] = (i, o)
    added = {_op_card(o) for o in ops if o.get("op") == "add_unit"}
    card_files = sorted((root / "cards").glob("*.yaml"))
    if not card_files:
        notes.append("No card files found for this group.")
    explanation = _explanation(task, edit, plan, req)
    base, cards = None, []
    for f in card_files:
        card = _yaml(f, notes)      # an unreadable card file is skipped, with a note
        if not card:
            continue
        cid = card["id"] = card.get("id") or f.stem
        kind = _kind(card, added)
        handle = op_of.get(cid)
        spec = slider_spec(card, handle[1] if handle else None)
        if handle:
            spec["target"] = ["op", handle[0]]
        fires = _first_mech(card, "fires_when")
        if kind == "direction":
            gate = handle[1].get("gate") if handle else (card.get("sensitivity") or {}).get("gate")
            fires = f"while {gate}" if gate else "always"
        elif kind == "new_unit":
            fires = str(card.get("intended") or fires)
        what = explanation["cards"].get(cid) or _first_mech(card, "meaning")
        if kind == "input":
            iname = str(card.get("input") or cid[2:])
            what = explanation["cards"].get(cid) or str(card.get("meaning") or "") or (
                f"Input {iname} (0/1); flipped, the network reads it as 1 − x")
        if not what and card.get("localize"):
            what, fires = _localize_only(card), "not studied yet"
        fires = explanation["fires_when"].get(cid, fires)
        cards.append({"id": cid, "name": str(card.get("input") or cid[2:]) if kind == "input" else cid, "layer": card.get("layer"), "kind": kind,
                      "what_it_does": what,
                      "fires_when": fires, "test_set": "input (no held-out test)" if kind == "input" else _test_set(card, members), "slider": spec,
                      "is_edit_handle": cid in handles or handle is not None})
        hashes = {str(v) for v in (card.get("weights") or {}).values() if v}
        if hashes:
            if base is None:
                try:
                    base = _base_hash(str(info["adapter"]))
                except Exception as e:  # noqa: BLE001 - shown as a note, never a server error
                    base = ""
                    notes.append(f"Could not load the original network to check the cards ({type(e).__name__}).")
            if base and hashes != {base}:
                notes.append(f"Card {cid} was measured on other weights than the current model; "
                             "its numbers may not apply.")
    present = {c["id"] for c in cards}
    referenced = list(handles) + [_op_card(o) for o in ops if _op_card(o)]
    for cid in dict.fromkeys(referenced):
        if cid not in present:
            notes.append(f"Card file for {cid} is missing: its slider is not shown.")
    order = {cid: n for n, cid in enumerate(handles)}
    for cid in op_of:
        order.setdefault(cid, len(order))
    cards.sort(key=lambda c: _sort_key(c, order))
    return {"request": str(req.get("request", "")), "ops": ops,
            "saved_values": {i: _op_value(o, _op_name(o)) for i, o in enumerate(ops)},
            "cards": cards, "explanation": {k: explanation[k] for k in ("steps", "in_network")},
            "measured": _measured(task, edit_card, req), "notes": notes}
